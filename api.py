"""
api.py — FastAPI com Streaming SSE para o Agentic RAG.

Endpoints:
  POST /chat/stream  → Streaming SSE (eventos por nó do grafo)
  POST /chat         → Resposta síncrona completa
  GET  /health       → Health check

Execução:
  uvicorn api:app --reload --host 0.0.0.0 --port 8000
"""

import asyncio
import json
import logging
import sys
from typing import AsyncGenerator, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import (
    LLM_GENERATION_MODEL,
    LLM_GRADER_MODEL,
    QDRANT_COLLECTION,
    QDRANT_URL,
    get_langfuse_handler,
)
from graph.graph import get_rag_graph

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# =============================================================================
# APLICAÇÃO FASTAPI
# =============================================================================

app = FastAPI(
    title="Agentic RAG API",
    description=(
        "API para o Agentic RAG usando LangGraph + LiteLLM + Qdrant. "
        "Implementa Corrective RAG (CRAG) e Adaptive RAG com streaming SSE. "
        "Traces registrados no Langfuse."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# MODELOS DE REQUEST / RESPONSE
# =============================================================================

class ChatRequest(BaseModel):
    """Requisição de chat."""
    question: str = Field(..., description="Pergunta do usuário", min_length=1)
    user: Optional[str] = "anonymous"
    user_id: Optional[str] = None
    chat_id: Optional[str] = None
    messages: Optional[List[dict]] = []

    model_config = {"json_schema_extra": {
        "example": {"question": "O que são transformers e como eles funcionam?"}
    }}


class ChatResponse(BaseModel):
    """Resposta síncrona do chat."""
    question: str
    generation: str
    route: str
    sources: List[dict]
    retries: int


# =============================================================================
# STREAMING SSE
# =============================================================================

def _sse_event(event: str, data: dict) -> str:
    """Formata um evento no padrão Server-Sent Events."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _chunk_text(text: str, chunk_size: int = 4) -> list[str]:
    """Divide o texto em chunks de ~chunk_size palavras para pseudo-streaming."""
    words = text.split(" ")
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        if i + chunk_size < len(words):
            chunk += " "
        chunks.append(chunk)
    return chunks


async def stream_rag_v2(
    question: str,
    chat_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    """
    Executa o grafo RAG via graph.astream(stream_mode="updates") e emite
    eventos SSE em tempo real. Usa asyncio.timeout como rede de segurança
    e try/finally para garantir que rag_finished SEMPRE seja emitido.

    Eventos SSE emitidos:
      rag_started         → início da execução
      query_routed        → decisão de roteamento (Adaptive RAG)
      documents_retrieved → docs recuperados do Qdrant
      documents_graded    → docs filtrados pelo grader (CRAG)
      query_rewritten     → query reescrita
      token               → chunk de texto da geração (pseudo-streaming)
      answer_generated    → texto completo da geração (cache)
      hallucination_check → resultado da verificação de alucinação (CRAG)
      quality_check       → resultado da verificação de qualidade
      rag_finished        → resposta final consolidada com fontes e metadados
      error               → erro durante a execução
    """
    accumulated_state: dict = {
        "question": question,
        "retries": 0,
        "hallucination_retries": 0,
        "documents": [],
        "generation": "",
        "route": "",
    }
    error_occurred = False

    yield _sse_event("rag_started", {
        "question": question,
        "message": "Agentic RAG iniciado",
    })

    try:
        graph = get_rag_graph()
        langfuse_handler = get_langfuse_handler(session_id=chat_id, user_id=user_id)

        # Timeout de 180s: previne hang infinito causado por LangGraph
        # não fechar o generator em alguns casos de edge (generate_direct → END).
        async with asyncio.timeout(180):
            async for event in graph.astream(
                {"question": question, "retries": 0, "hallucination_retries": 0},
                config={"callbacks": [langfuse_handler]},
                stream_mode="updates",
            ):
                # LangGraph 1.x pode emitir o estado final como {"__end__": state}
                # ou como o update normal de cada nó. Tratamos todos os casos.
                for node_name, node_output in event.items():
                    # Nó sentinel de fim de grafo — apenas ignora
                    if node_name == "__end__":
                        logger.info("📡 Nó: __end__ (grafo finalizado)")
                        break

                    # Acumula estado para o evento rag_finished
                    if node_output is not None:
                        for k, v in node_output.items():
                            if v is not None:
                                accumulated_state[k] = v

                    logger.info(f"📡 Nó: {node_name}")

                    # ----------------------------------------------------------
                    if node_name == "query_router":
                        route = (node_output or {}).get("route", "unknown")
                        yield _sse_event("query_routed", {
                            "route": route,
                            "message": (
                                "📚 Rota: consultando o livro"
                                if route == "vectorstore"
                                else "⚡ Rota: resposta direta"
                            ),
                        })

                    elif node_name == "retrieve":
                        docs = (node_output or {}).get("documents", [])
                        yield _sse_event("documents_retrieved", {
                            "count": len(docs),
                            "pages": [d.metadata.get("page", "?") for d in docs],
                            "message": f"🔍 {len(docs)} documento(s) recuperado(s)",
                        })

                    elif node_name == "grade_documents":
                        docs = (node_output or {}).get("documents", [])
                        yield _sse_event("documents_graded", {
                            "relevant_count": len(docs),
                            "pages": [d.metadata.get("page", "?") for d in docs],
                            "message": f"📋 {len(docs)} doc(s) relevante(s) após filtragem",
                        })

                    elif node_name == "rewrite_query":
                        retry = (node_output or {}).get("retries", 0)
                        yield _sse_event("query_rewritten", {
                            "new_question": (node_output or {}).get("question", ""),
                            "retry": retry,
                            "message": f"✍️ Query reescrita (tentativa {retry}/3)",
                        })

                    elif node_name in ("generate", "generate_direct"):
                        gen = (node_output or {}).get("generation", "")
                        # Pseudo-streaming: divide em chunks de 4 palavras
                        for chunk in _chunk_text(gen):
                            yield _sse_event("token", {"token": chunk, "node": node_name})
                        yield _sse_event("answer_generated", {
                            "generation": gen,
                            "node": node_name,
                            "message": "🧠 Resposta gerada",
                        })

                    elif node_name == "check_hallucination":
                        is_grounded = (node_output or {}).get("is_grounded", True)
                        hall_retries = (node_output or {}).get("hallucination_retries", 0)
                        yield _sse_event("hallucination_check", {
                            "is_grounded": is_grounded,
                            "hallucination_retries": hall_retries,
                            "message": "🔬 Verificação de fundamentação concluída",
                        })

                    elif node_name == "check_answer_quality":
                        is_quality_ok = (node_output or {}).get("is_quality_ok", True)
                        yield _sse_event("quality_check", {
                            "is_quality_ok": is_quality_ok,
                            "message": "✅ Verificação de qualidade concluída",
                        })

    except asyncio.TimeoutError:
        logger.warning("⏰ Timeout (180s) no astream — emitindo rag_finished com estado parcial")

    except Exception as e:
        logger.exception(f"Erro no streaming RAG: {e}")
        yield _sse_event("error", {
            "message": f"Erro: {str(e)}",
            "error_type": type(e).__name__,
        })
        error_occurred = True

    finally:
        # rag_finished é emitido SEMPRE — independente de exceções ou timeout.
        # Sem isso, o cliente (Open WebUI) fica aguardando indefinidamente.
        if not error_occurred:
            docs = accumulated_state.get("documents", [])
            sources = []
            for d in docs:
                try:
                    sources.append({
                        "page": d.metadata.get("page", "?"),
                        "file": d.metadata.get("file_path", ""),
                        "preview": d.page_content[:200] + "...",
                    })
                except Exception:
                    pass  # Documento malformado — ignora

            logger.info("📤 Emitindo rag_finished")
            yield _sse_event("rag_finished", {
                "question": question,
                "generation": accumulated_state.get("generation", ""),
                "route": accumulated_state.get("route", ""),
                "sources": sources,
                "retries": accumulated_state.get("retries", 0),
                "hallucination_retries": accumulated_state.get("hallucination_retries", 0),
                "message": "Agentic RAG concluído com sucesso",
            })


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.post(
    "/chat/stream",
    summary="Chat com Streaming SSE",
    response_description="Stream de eventos SSE com o progresso do RAG",
)
async def chat_stream(request: ChatRequest):
    """
    Envia uma pergunta e recebe os eventos do Agentic RAG em tempo real
    via Server-Sent Events (SSE). Cada evento representa um passo do grafo.
    """
    print(f'request: {request}')
    return StreamingResponse(
        stream_rag_v2(request.question, chat_id=request.chat_id, user_id=request.user_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post(
    "/chat",
    response_model=ChatResponse,
    summary="Chat Síncrono",
    response_description="Resposta completa do Agentic RAG",
)
async def chat(request: ChatRequest):
    """Envia uma pergunta e aguarda a resposta completa (sem streaming)."""
    try:
        graph = get_rag_graph()
        langfuse_handler = get_langfuse_handler(session_id=request.chat_id, user_id=request.user_id)
        final_state = await graph.ainvoke(
            {"question": request.question, "retries": 0, "hallucination_retries": 0},
            config={"callbacks": [langfuse_handler]},
        )

        docs = final_state.get("documents", [])
        sources = [
            {
                "page": d.metadata.get("page", "?"),
                "file": d.metadata.get("file_path", ""),
                "preview": d.page_content[:300] + "...",
            }
            for d in docs
        ]

        return ChatResponse(
            question=request.question,
            generation=final_state.get("generation", ""),
            route=final_state.get("route", ""),
            sources=sources,
            retries=final_state.get("retries", 0),
        )

    except Exception as e:
        logger.exception(f"Erro no chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", summary="Health Check")
async def health():
    """Verifica o estado da API e suas dependências."""
    return {
        "status": "ok",
        "service": "agentic-rag",
        "version": "1.0.0",
        "config": {
            "llm_generation": LLM_GENERATION_MODEL,
            "llm_grader": LLM_GRADER_MODEL,
            "qdrant_url": QDRANT_URL,
            "collection": QDRANT_COLLECTION,
        },
    }


# =============================================================================
# EXECUÇÃO DIRETA
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )

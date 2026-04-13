"""
title: Agentic RAG Pipeline
author: asferreira
date: 2026-04-10
version: 1.0
license: MIT
description: >
  Pipeline Open WebUI que conecta ao Agentic RAG (LangGraph + Groq + Qdrant).
  Implementa Corrective RAG + Adaptive RAG com streaming em tempo real,
  exibindo cada etapa do grafo: routing, retrieval, grading, rewrite, geração
  e verificações de alucinação e qualidade.
requirements: requests, sseclient-py
"""

import json
import logging
from typing import AsyncGenerator, Dict, Generator, Iterator, List, Optional, Union

import requests
import sseclient
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class Pipe:
    """
    Pipeline Open WebUI para o Agentic RAG (LangGraph + Groq + Qdrant).

    Conecta ao endpoint /chat/stream da API FastAPI e faz streaming
    dos eventos SSE de cada nó do grafo LangGraph, exibindo o progresso
    em tempo real no chat do Open WebUI.
    """

    # =========================================================================
    # VALVES — Configurações ajustáveis pela interface do Open WebUI
    # =========================================================================

    class Valves(BaseModel):
        """Configurações do pipeline, editáveis no painel Admin do Open WebUI."""

        RAG_API_URL: str = Field(
            default="http://host.docker.internal:8000",
            description=(
                "URL base da API do Agentic RAG. "
                "Use 'host.docker.internal' se o Open WebUI roda em Docker "
                "e a API roda na máquina host. "
                "Use 'http://localhost:8000' se ambos rodam localmente."
            ),
        )
        SHOW_RAG_STEPS: bool = Field(
            default=True,
            description=(
                "Exibir os passos do grafo RAG durante a execução "
                "(routing, retrieval, grading, etc.). "
                "Desative para exibir somente a resposta final."
            ),
        )
        SHOW_SOURCES: bool = Field(
            default=True,
            description="Exibir as fontes (páginas do livro) usadas na resposta.",
        )
        REQUEST_TIMEOUT: int = Field(
            default=300,
            description="Timeout em segundos para a requisição à API do RAG.",
        )
        CREATE_FOLLOW_UPS: bool = Field(
            default=True,
            description=(
                "Permitir que o Open WebUI gere follow-ups sugeridos após cada resposta. "
                "Se desabilitado, a request de follow-up é ignorada e retorna lista vazia."
            ),
        )
        CREATE_TITLE: bool = Field(
            default=True,
            description=(
                "Permitir que o Open WebUI gere um título para a conversa. "
                "Se desabilitado, a request de título é ignorada e retorna string vazia."
            ),
        )
        CREATE_TAGS: bool = Field(
            default=True,
            description=(
                "Permitir que o Open WebUI gere tags para a conversa. "
                "Se desabilitado, a request de tags é ignorada e retorna lista vazia."
            ),
        )

    # =========================================================================
    # INICIALIZAÇÃO
    # =========================================================================

    def __init__(self):
        self.name = "Agentic RAG — Hands-On LLM Book"
        self.valves = self.Valves()

    async def on_startup(self):
        logger.info(f"[{self.name}] Pipeline iniciado — API: {self.valves.RAG_API_URL}")

    async def on_shutdown(self):
        logger.info(f"[{self.name}] Pipeline encerrado")

    # =========================================================================
    # HELPER DE STATUS — caixa suspensa do Open WebUI
    # =========================================================================

    def _status(self, message: str = "", status: str = "in_progress", done: bool = False) -> Dict:
        """Emite um evento de status para o Open WebUI.

        Open WebUI exibe esses eventos numa caixa suspensa colapsável
        que some após o processamento, mantendo o chat limpo.

        Args:
            message: Texto a exibir na caixa de status. String vazia limpa o status.
            status: Status do evento (opcional).
            done: True indica que o processamento terminou (ícone de check).
        """
        return {
            "event": {
                "type": "status",
                "data": {"status": status, 
                         "description": message,  
                         "done": done},
            }
        }

    # =========================================================================
    # CLASSIFICADOR DE REQUEST
    # =========================================================================

    def _classify_request(self, question: str) -> str:
        """Identifica qual das 4 categorias de request o Open WebUI está enviando.

        O Open WebUI sempre preficia tasks de sistema com '### Task:\n'.
        O padrão foi identificado a partir dos prompts reais enviados pelo Open WebUI.

        Returns:
            'user_message' | 'follow_ups' | 'title' | 'tags'
        """
        if not question.startswith("### Task:\n"):
            return "user_message"
        if "follow-up" in question or '"follow_ups"' in question:
            return "follow_ups"
        if "word title" in question or '"title"' in question:
            return "title"
        if "broad tags" in question or '"tags"' in question:
            return "tags"
        # Task genérica desconhecida — trata como mensagem do usuário
        return "user_message"

    # =========================================================================
    # PIPE PRINCIPAL
    # =========================================================================

    # Stubs retornados quando uma task do sistema está desabilitada via Valve
    _DISABLED_STUBS = {
        "follow_ups": '{"follow_ups": []}',
        "title": '{"title": ""}',
        "tags": '{"tags": []}',
    }

    async def pipe(
        self,
        body: dict,
        __metadata__: Optional[Dict] = None,
        __user__: Optional[Dict] = None,
    ) -> AsyncGenerator[Union[str, Dict], None]:
        """
        Ponto de entrada do pipeline.

        Classifica a request antes de enviá-la ao agente:
        - user_message → fluxo RAG completo com status e fontes
        - follow_ups / title / tags → encaminha ao agente sem UI de steps;
          se a valve correspondente estiver desabilitada, retorna stub JSON
          imediatamente sem chamar a API.
        """
        messages = body.get("messages", [])
        if not messages:
            yield "❌ Nenhuma mensagem fornecida."
            return

        question = messages[-1].get("content", "").strip()
        if not question:
            yield "❌ Mensagem vazia."
            return

        request_type = self._classify_request(question)
        logger.info(f"Request classificada como: {request_type!r}")

        # Verifica se a task do sistema está habilitada
        if request_type in self._DISABLED_STUBS:
            valve_enabled = {
                "follow_ups": self.valves.CREATE_FOLLOW_UPS,
                "title": self.valves.CREATE_TITLE,
                "tags": self.valves.CREATE_TAGS,
            }[request_type]
            if not valve_enabled:
                logger.info(f"Task '{request_type}' desabilitada — retornando stub")
                yield self._DISABLED_STUBS[request_type]
                return

        # Para mensagens do usuário: exibe status de processamento e RAG steps
        # Para tasks do sistema (follow_ups / title / tags): sem UI de RAG
        is_system_task = request_type != "user_message"

        if not is_system_task:
            yield self._status("🤖 Agentic RAG processando sua pergunta...")

        async for chunk in self._stream_response(
            question=question,
            api_url=self.valves.RAG_API_URL,
            show_steps=self.valves.SHOW_RAG_STEPS and not is_system_task,
            show_sources=self.valves.SHOW_SOURCES and not is_system_task,
            timeout=self.valves.REQUEST_TIMEOUT,
        ):
            yield chunk

    # =========================================================================
    # STREAMING SSE
    # =========================================================================

    async def _stream_response(
        self,
        question: str,
        api_url: str,
        show_steps: bool,
        show_sources: bool,
        timeout: int,
    ) -> AsyncGenerator[str, None]:
        """
        Conecta ao endpoint /chat/stream da API e converte os eventos SSE
        em texto Markdown formatado para o Open WebUI.

        Eventos tratados:
          rag_started         → cabeçalho de início (se show_steps)
          query_routed        → ícone de rota escolhida (se show_steps)
          documents_retrieved → count de docs recuperados (se show_steps)
          documents_graded    → docs relevantes filtrados (se show_steps)
          query_rewritten     → query reescrita (se show_steps)
          answer_generated    → resposta gerada (sempre)
          hallucination_check → verificação de alucinação (se show_steps)
          quality_check       → verificação de qualidade (se show_steps)
          rag_finished        → fontes do livro (se show_sources)
          error               → mensagem de erro formatada
        """
        try:
            response = requests.post(
                f"{api_url}/chat/stream",
                json={"question": question},
                headers={
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                },
                stream=True,
                timeout=timeout,
            )
            response.raise_for_status()

            client = sseclient.SSEClient(response)
            final_generation = ""
            final_sources = []
            final_route = ""
            streaming_started = False  # True após o primeiro token ser emitido

            for event in client.events():
                # Parse do JSON do evento
                try:
                    data = json.loads(event.data)
                except json.JSONDecodeError:
                    continue

                event_type = event.event

                logging.info(f"Evento recebido: {event_type} | Dados: {data}")

                # ----------------------------------------------------------
                # rag_started — Início do processamento
                # ----------------------------------------------------------
                if event_type == "rag_started":
                    if show_steps:
                        yield self._status("🤖 Agentic RAG iniciado...")

                # ----------------------------------------------------------
                # query_routed — Decisão de roteamento (Adaptive RAG)
                # ----------------------------------------------------------
                elif event_type == "query_routed":
                    route = data.get("route", "")
                    final_route = route
                    if show_steps:
                        if route == "vectorstore":
                            yield self._status("📚 Rota: consultando o livro Hands-On LLMs...")
                        else:
                            yield self._status("⚡ Rota: resposta direta (sem consulta ao livro)")

                # ----------------------------------------------------------
                # documents_retrieved — Documentos recuperados do Qdrant
                # ----------------------------------------------------------
                elif event_type == "documents_retrieved":
                    if show_steps:
                        count = data.get("count", 0)
                        pages = data.get("pages", [])
                        pages_str = ", ".join(str(p) for p in pages) if pages else "?"
                        yield self._status(
                            f"🔍 Retrieval: {count} documento(s) encontrado(s) "
                            f"(páginas: {pages_str})"
                        )

                # ----------------------------------------------------------
                # documents_graded — Filtragem CRAG
                # ----------------------------------------------------------
                elif event_type == "documents_graded":
                    if show_steps:
                        count = data.get("relevant_count", 0)
                        pages = data.get("pages", [])
                        pages_str = ", ".join(str(p) for p in pages) if pages else "nenhuma"
                        if count > 0:
                            yield self._status(
                                f"✅ Grading: {count} documento(s) relevante(s) "
                                f"(páginas: {pages_str})"
                            )
                        else:
                            yield self._status(
                                "⚠️ Grading: nenhum doc relevante — reescrevendo a query..."
                            )

                # ----------------------------------------------------------
                # query_rewritten — Query reescrita para nova busca
                # ----------------------------------------------------------
                elif event_type == "query_rewritten":
                    if show_steps:
                        retry = data.get("retry", 1)
                        yield self._status(f"✍️ Query reescrita (tentativa {retry}/3)...")

                # ----------------------------------------------------------
                # token — Token individual da geração (streaming real)
                # ----------------------------------------------------------
                elif event_type == "token":
                    token = data.get("token", "")
                    if token:
                        if not streaming_started:
                            if show_steps:
                                # Limpa o status antes do primeiro token
                                yield self._status("🧠 Gerando resposta...", done=True)
                            streaming_started = True
                        yield token

                # ----------------------------------------------------------
                # answer_generated — Texto completo (armazenado; tokens já
                # foram transmitidos via streaming, apenas atualiza o cache)
                # ----------------------------------------------------------
                elif event_type == "answer_generated":
                    final_generation = data.get("generation", "")

                # ----------------------------------------------------------
                # hallucination_check — Verificação de alucinação
                # ----------------------------------------------------------
                elif event_type == "hallucination_check":
                    if show_steps:
                        yield self._status("🔬 Verificando fundamentação da resposta...")

                # ----------------------------------------------------------
                # quality_check — Verificação de qualidade
                # ----------------------------------------------------------
                elif event_type == "quality_check":
                    if show_steps:
                        yield self._status("✅ Verificando qualidade da resposta...")

                # ----------------------------------------------------------
                # rag_finished — Evento final com tudo consolidado
                # ----------------------------------------------------------
                elif event_type == "rag_finished":
                    final_generation = data.get("generation", final_generation)
                    final_sources = data.get("sources", [])
                    retries = data.get("retries", 0)
                    hall_retries = data.get("hallucination_retries", 0)

                    if not streaming_started:
                        # Tokens não chegaram (ex: rota direta sem token stream)
                        # Emite a resposta completa de uma vez
                        parts = []
                        if show_steps and retries > 0:
                            parts.append(f"🔄 *{retries} reescrita(s) de query*")
                        if show_steps and hall_retries > 0:
                            parts.append(f"🔬 *{hall_retries} regeneração(ies) por alucinação*")
                        if show_steps:
                            retries_info = " | ".join(parts)
                            yield self._status(
                                f"✅ Concluído" + (f" | {retries_info}" if retries_info else ""),
                                status="complete",
                                done=True,
                            )
                        else:
                            yield self._status("", status="complete", done=True)
                        yield final_generation
                    else:
                        # Tokens já foram transmitidos — emite status final
                        if show_steps:
                            parts = []
                            if retries > 0:
                                parts.append(f"{retries} reescrita(s)")
                            if hall_retries > 0:
                                parts.append(f"{hall_retries} regeneração(ies)")
                            retries_info = " | ".join(parts)
                            yield self._status(
                                "✅ Resposta gerada" + (f" | {retries_info}" if retries_info else ""),
                                status="complete",
                                done=True,
                            )

                    # Fontes sempre emitidas como texto no chat
                    if show_sources and final_sources:
                        yield "\n\n---\n\n**📚 Fontes do livro *Hands-On Large Language Models*:**\n\n"
                        for src in final_sources:
                            page = src.get("page", "?")
                            preview = src.get("preview", "")
                            preview_short = preview[:120].replace("\n", " ") + "..."
                            yield f"- **Página {page}:** *{preview_short}*\n"

                # ----------------------------------------------------------
                # error — Erro durante a execução
                # ----------------------------------------------------------
                elif event_type == "error":
                    msg = data.get("message", "Erro desconhecido")
                    error_type = data.get("error_type", "")
                    yield self._status(f"❌ Erro ({error_type}): {msg}", done=True)
                    yield f"\n❌ **Erro** ({error_type}): {msg}\n"

        # =========================================================================
        # TRATAMENTO DE ERROS DE CONEXÃO
        # =========================================================================

        except requests.exceptions.ConnectionError:
            yield (
                "❌ **Erro de conexão:** Não foi possível conectar à API do Agentic RAG.\n\n"
                f"Verifique se a API está rodando em `{api_url}`.\n\n"
                "**Para iniciar a API:**\n"
                "```bash\n"
                "cd /home/asferreira/langgraph/agentic_rag\n"
                "conda run -n arnould uvicorn api:app --host 0.0.0.0 --port 8000\n"
                "```"
            )

        except requests.exceptions.Timeout:
            yield (
                f"❌ **Timeout:** A requisição excedeu {timeout}s.\n\n"
                "Tente aumentar o `REQUEST_TIMEOUT` nas configurações do pipeline."
            )

        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response else "?"
            yield f"❌ **Erro HTTP {status}:** {str(e)}\n"

        except Exception as e:
            logger.exception(f"Erro inesperado no pipeline: {e}")
            yield f"❌ **Erro inesperado:** {str(e)}\n"

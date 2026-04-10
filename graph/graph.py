"""
graph/graph.py — Construção e compilação do grafo Agentic RAG.

Monta o StateGraph conectando todos os nós e edges condicionais,
implementando o fluxo Corrective + Adaptive RAG.

Fluxo:
  START
    ↓
  query_router ──────────────────────────────────┐
    │ (vectorstore)                               │ (direct)
    ↓                                             ↓
  retrieve                               generate_direct
    ↓                                             ↓
  grade_documents                               END
    │
    ├─ (docs relevantes) → generate
    └─ (sem docs / N retries) → rewrite_query → retrieve
                                      ↕ (loop max MAX_RETRIES)
  generate
    ↓
  check_hallucination
    │
    ├─ (fundamentada) → check_answer_quality
    └─ (alucinação)   → generate (regenera)

  check_answer_quality
    │
    ├─ (resolve) → END
    └─ (não resolve) → rewrite_query → retrieve (nova busca)
"""

import logging

from langgraph.graph import END, START, StateGraph

from graph.nodes import (
    check_answer_quality,
    check_hallucination,
    generate,
    generate_direct,
    grade_documents,
    query_router,
    retrieve,
    rewrite_query,
    route_after_grading,
    route_after_hallucination_check,
    route_after_quality_check,
    route_by_query,
)
from graph.state import RAGState

logger = logging.getLogger(__name__)


def build_rag_graph() -> StateGraph:
    """
    Constrói e compila o grafo do Agentic RAG.

    Returns:
        StateGraph compilado, pronto para invocar com ainvoke() / astream()
    """
    workflow = StateGraph(RAGState)

    # =========================================================================
    # REGISTRAR NÓS
    # =========================================================================
    workflow.add_node("query_router", query_router)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("generate", generate)
    workflow.add_node("generate_direct", generate_direct)
    workflow.add_node("check_hallucination", check_hallucination)
    workflow.add_node("check_answer_quality", check_answer_quality)

    # =========================================================================
    # EDGES DIRETAS (relações fixas)
    # =========================================================================
    workflow.add_edge(START, "query_router")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_edge("rewrite_query", "retrieve")       # Após reescrita → nova busca
    workflow.add_edge("generate", "check_hallucination")
    workflow.add_edge("generate_direct", END)

    # =========================================================================
    # EDGES CONDICIONAIS
    # =========================================================================

    # 1. Após router: vectorstore → retrieve | direct → generate_direct
    workflow.add_conditional_edges(
        "query_router",
        route_by_query,
        {
            "retrieve": "retrieve",
            "generate_direct": "generate_direct",
        },
    )

    # 2. Após grading: docs relevantes → generate | sem docs → rewrite_query
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
        },
    )

    # 3. Após hallucination check: fundamentada → quality check | alucinação → generate
    workflow.add_conditional_edges(
        "check_hallucination",
        route_after_hallucination_check,
        {
            "check_answer_quality": "check_answer_quality",
            "generate": "generate",
        },
    )

    # 4. Após quality check: resolve → END | não resolve → rewrite_query
    workflow.add_conditional_edges(
        "check_answer_quality",
        route_after_quality_check,
        {
            "__end__": END,
            "rewrite_query": "rewrite_query",
        },
    )

    # =========================================================================
    # COMPILAR
    # =========================================================================
    app = workflow.compile()
    logger.info("✅ Grafo Agentic RAG compilado com sucesso")
    return app


# Instância singleton do grafo (lazy-loaded)
_graph_instance = None


def get_rag_graph():
    """Retorna a instância singleton do grafo compilado."""
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = build_rag_graph()
    return _graph_instance


# =============================================================================
# EXECUÇÃO DIRETA (smoke test)
# =============================================================================

if __name__ == "__main__":
    import asyncio
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    async def smoke_test():
        question = sys.argv[1] if len(sys.argv) > 1 else "O que são embeddings e como eles funcionam?"

        print("\n" + "=" * 70)
        print(f"🤖  AGENTIC RAG — Smoke Test")
        print(f"❓  Pergunta: {question}")
        print("=" * 70 + "\n")

        graph = get_rag_graph()

        final_state = await graph.ainvoke(
            {"question": question, "retries": 0},
        )

        print("\n" + "=" * 70)
        print("🎯  RESPOSTA FINAL:")
        print("=" * 70)
        print(final_state["generation"])
        print("=" * 70 + "\n")

        if final_state.get("documents"):
            print(f"📚  Fontes usadas: {len(final_state['documents'])} documento(s)")
            for doc in final_state["documents"]:
                print(f"   → Página {doc.metadata.get('page', '?')}")

    asyncio.run(smoke_test())

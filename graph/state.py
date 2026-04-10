"""
graph/state.py — Estado compartilhado do grafo Agentic RAG.

O RAGState é o "sangue" que flui por todos os nós do grafo.
Cada nó pode ler e atualizar este estado.
"""

from typing import List
from typing_extensions import TypedDict
from langchain_core.documents import Document


class RAGState(TypedDict):
    """
    Estado do grafo Agentic RAG.

    Campos:
        question             : Pergunta original do usuário (imutável durante a execução)
        generation           : Resposta gerada pelo LLM (atualizada pelo nó 'generate')
        documents            : Documentos recuperados do Qdrant (filtrados pelo grader)
        retries              : Contador de tentativas de reescrita + rebusca (max = MAX_RETRIES)
        hallucination_retries: Contador do loop generate → check_hallucination (max = MAX_RETRIES)
        route                : Rota escolhida pelo query_router ("vectorstore" | "direct")
        is_grounded          : Resultado do check_hallucination — evita 2ª chamada LLM no router
        is_quality_ok        : Resultado do check_answer_quality — evita 2ª chamada LLM no router
    """
    question: str
    generation: str
    documents: List[Document]
    retries: int
    hallucination_retries: int
    route: str
    is_grounded: bool
    is_quality_ok: bool

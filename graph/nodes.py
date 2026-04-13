"""
graph/nodes.py — Todos os nós do grafo Agentic RAG.

Implementa as duas estratégias combinadas:

  Adaptive RAG  → query_router: classifica se a query precisa de RAG ou resposta direta
  Corrective RAG → grade_documents: filtra docs irrelevantes
                   rewrite_query: melhora a busca quando docs são fracos
                   check_hallucination: garante que a resposta está ancorada nos docs
                   check_answer_quality: garante que a resposta resolve a pergunta

Nós:
  query_router        → decide a rota (vectorstore | direct)
  retrieve            → busca documentos no Qdrant
  grade_documents     → filtra documentos irrelevantes (CRAG)
  rewrite_query       → reescreve a query para melhorar retrieval (CRAG)
  generate            → gera a resposta com base no contexto
  check_hallucination → verifica se a resposta está fundamentada (CRAG)
  check_answer_quality→ verifica se a resposta resolve a pergunta
"""

import logging
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from config import (
    MAX_RETRIES,
    RETRIEVER_TOP_K,
    get_llm_generation,
    get_llm_grader,
    get_vector_store,
)
from graph.state import RAGState

logger = logging.getLogger(__name__)


# =============================================================================
# SCHEMAS PYDANTIC — Structured Output para decisões binárias
# =============================================================================

class RouteDecision(BaseModel):
    """Decisão de roteamento da query."""
    route: Literal["vectorstore", "direct"] = Field(
        description=(
            "'vectorstore' se a pergunta é sobre LLMs, NLP, transformers, embeddings, "
            "fine-tuning, BERT, GPT, RAG ou qualquer tópico coberto pelo livro "
            "'Hands-On Large Language Models'. "
            "'direct' para tudo que não requer consulta ao livro (saudações, "
            "perguntas de conhecimento geral, etc.)."
        )
    )


class GradeDocument(BaseModel):
    """Avaliação de relevância de um documento."""
    score: Literal["yes", "no"] = Field(
        description=(
            "'yes' se o documento contém informação relevante para responder "
            "à pergunta do usuário. 'no' caso contrário."
        )
    )


class HallucinationCheck(BaseModel):
    """Verificação de alucinação na resposta."""
    grounded: Literal["yes", "no"] = Field(
        description=(
            "'yes' se TODAS as afirmações da resposta estão suportadas pelos "
            "documentos fornecidos. 'no' se a resposta contém afirmações não "
            "fundamentadas nos documentos."
        )
    )


class AnswerQuality(BaseModel):
    """Verificação de qualidade da resposta."""
    resolves: Literal["yes", "no"] = Field(
        description=(
            "'yes' se a resposta resolve completamente a pergunta do usuário. "
            "'no' se a resposta é incompleta, vaga ou evasiva."
        )
    )


# =============================================================================
# NÓ 1: QUERY ROUTER — Adaptive RAG
# =============================================================================

def query_router(state: RAGState) -> dict:
    """
    Classifica a query e decide a rota:
    - 'vectorstore': pergunta que requer busca no livro
    - 'direct': resposta direta sem RAG (saudações, conhecimento geral)

    Usa o modelo leve (grader) para eficiência.
    Tasks de sistema do Open WebUI (prefixo '### Task:\\n') são roteadas
    diretamente sem chamar o LLM.
    """
    logger.info("🔀 [query_router] Classificando query...")

    # Fast-path: tasks de sistema do Open WebUI nunca precisam do vectorstore.
    # Evita chamar o LLM desnecessariamente para follow-ups, títulos e tags.
    if state["question"].startswith("### Task:\n"):
        logger.info("   → Sistema task detectada → direct (fast-path)")
        return {"route": "direct", "retries": 0}

    llm = get_llm_grader()
    structured_llm = llm.with_structured_output(RouteDecision)

    system_prompt = (
        "Você é um roteador especialista. Sua tarefa é decidir se uma pergunta "
        "deve ser respondida consultando o livro 'Hands-On Large Language Models' "
        "(vectorstore) ou se pode ser respondida diretamente sem consulta.\n\n"
        "O livro cobre: LLMs, NLP, transformers, embeddings, fine-tuning, BERT, "
        "GPT, RAG, modelos de linguagem, representações de texto, classificação de texto, "
        "geração de texto, busca semântica, e tópicos relacionados.\n\n"
        "Responda com 'vectorstore' ou 'direct'."
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Pergunta: {question}"),
    ])

    chain = prompt | structured_llm
    result: RouteDecision = chain.invoke({"question": state["question"]})

    logger.info(f"   → Rota escolhida: {result.route}")
    return {"route": result.route, "retries": 0}


# =============================================================================
# NÓ 2: RETRIEVE — Busca no Qdrant
# =============================================================================

def retrieve(state: RAGState) -> dict:
    """
    Recupera os documentos mais relevantes do Qdrant usando similaridade vetorial.
    Usa os top-k documentos configurados em RETRIEVER_TOP_K.
    """
    logger.info(f"🔍 [retrieve] Buscando no Qdrant — k={RETRIEVER_TOP_K}...")

    vector_store = get_vector_store()
    documents = vector_store.similarity_search(
        query=state["question"],
        k=RETRIEVER_TOP_K,
    )

    logger.info(f"   → {len(documents)} documento(s) recuperado(s)")
    return {"documents": documents}


# =============================================================================
# NÓ 3: GRADE DOCUMENTS — Corrective RAG
# =============================================================================

def grade_documents(state: RAGState) -> dict:
    """
    Avalia a relevância de cada documento recuperado em relação à pergunta.
    Remove documentos irrelevantes, mantendo apenas os que realmente ajudam.

    Esta é a peça central do CRAG — evita que o LLM use contexto ruim.
    """
    logger.info("📋 [grade_documents] Avaliando relevância dos documentos...")

    llm = get_llm_grader()
    structured_llm = llm.with_structured_output(GradeDocument)

    system_prompt = (
        "Você é um avaliador de relevância de documentos para um sistema RAG. "
        "Dado um documento e uma pergunta, avalie se o documento contém informação "
        "relevante para responder à pergunta.\n\n"
        "Seja rigoroso mas justo: o documento não precisa responder completamente "
        "à pergunta, mas deve conter informação útil e relacionada ao tema.\n\n"
        "Responda com 'yes' (relevante) ou 'no' (irrelevante)."
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Pergunta: {question}\n\nDocumento:\n{document}"),
    ])

    chain = prompt | structured_llm

    relevant_docs = []
    for doc in state["documents"]:
        result: GradeDocument = chain.invoke({
            "question": state["question"],
            "document": doc.page_content,
        })
        if result.score == "yes":
            relevant_docs.append(doc)
            logger.info(f"   ✅ Doc relevante (pág. {doc.metadata.get('page', '?')})")
        else:
            logger.info(f"   ❌ Doc descartado (pág. {doc.metadata.get('page', '?')})")

    logger.info(f"   → {len(relevant_docs)}/{len(state['documents'])} documentos mantidos")
    return {"documents": relevant_docs}


# =============================================================================
# NÓ 4: REWRITE QUERY — Corrective RAG
# =============================================================================

def rewrite_query(state: RAGState) -> dict:
    """
    Reescreve a query para melhorar a recuperação de documentos.
    Acionado quando o grader encontra documentos insuficientes.

    O objetivo é tornar a query mais específica, semântica e alinhada
    ao vocabulário do livro para melhorar o match vetorial.
    """
    logger.info("✍️  [rewrite_query] Reescrevendo query...")

    llm = get_llm_grader()

    system_prompt = (
        "Você é um especialista em reformulação de queries para sistemas de busca semântica. "
        "Sua tarefa é reescrever a pergunta do usuário para melhorar a recuperação "
        "de documentos relevantes em um vector store sobre LLMs e NLP.\n\n"
        "Técnicas a usar:\n"
        "- Use terminologia técnica específica do domínio\n"
        "- Expanda siglas e abreviações\n"
        "- Adicione conceitos relacionados e sinônimos\n"
        "- Mantenha o foco na intenção original\n\n"
        "Retorne APENAS a query reescrita, sem explicações."
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Query original: {state['question']}"),
    ]

    response = llm.invoke(messages)
    rewritten = response.content.strip()

    logger.info(f"   → Query reescrita: {rewritten[:100]}...")
    return {"question": rewritten, "retries": state.get("retries", 0) + 1}


# =============================================================================
# NÓ 5: GENERATE — Geração da Resposta
# =============================================================================

def generate(state: RAGState) -> dict:
    """
    Gera a resposta final usando o modelo mais capaz (gpt-oss-120b).
    O contexto é formado pelos documentos filtrados pelo grader.

    Instrui o LLM a:
    - Basear-se SOMENTE nos documentos fornecidos
    - Citar as fontes (páginas do livro)
    - Admitir quando não sabe, em vez de alucinar
    """
    logger.info("🧠 [generate] Gerando resposta...")

    llm = get_llm_generation()

    # Formata o contexto com as fontes
    if state["documents"]:
        context = "\n\n---\n\n".join(
            f"[Fonte: página {doc.metadata.get('page', '?')}]\n{doc.page_content}"
            for doc in state["documents"]
        )
    else:
        context = "Nenhum documento relevante foi encontrado."

    system_prompt = """Você é um assistente especializado no livro 'Hands-On Large Language Models' 
de Jay Alammar e Maarten Grootendorst.

Responda à pergunta do usuário com base EXCLUSIVAMENTE nos documentos fornecidos como contexto.

Instruções:
1. Use APENAS informações presentes nos documentos - não invente nem extrapole
2. Cite as páginas do livro quando relevante (ex: "Conforme a página X do livro...")
3. Se o contexto não for suficiente para responder, diga claramente: "Com base nos trechos disponíveis, não tenho informação suficiente para responder sobre..."
4. Organize sua resposta de forma clara e estruturada
5. Responda no mesmo idioma da pergunta do usuário
6. Seja preciso e técnico quando o tema exigir"""

    human_message = f"""Contexto do livro:
{context}

---

Pergunta: {state["question"]}"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_message),
    ]

    response = llm.invoke(messages)
    generation = response.content

    logger.info(f"   → Resposta gerada ({len(generation)} chars)")
    return {"generation": generation}


# =============================================================================
# NÓ 6: GENERATE DIRECT — Resposta sem RAG (rota "direct")
# =============================================================================

def generate_direct(state: RAGState) -> dict:
    """
    Gera uma resposta direta sem consultar o vector store.
    Acionado pelo router para queries que não precisam do livro.
    """
    logger.info("⚡ [generate_direct] Gerando resposta direta...")

    llm = get_llm_generation()

    messages = [
        SystemMessage(content=(
            "Você é um assistente prestativo especializado em LLMs e NLP. "
            "Responda de forma direta, clara e no mesmo idioma da pergunta."
        )),
        HumanMessage(content=state["question"]),
    ]

    response = llm.invoke(messages)
    logger.info("   → Resposta direta gerada")
    return {"generation": response.content, "documents": []}


# =============================================================================
# NÓ 7: CHECK HALLUCINATION — Corrective RAG
# =============================================================================

def check_hallucination(state: RAGState) -> dict:
    """
    Verifica se a resposta gerada está fundamentada nos documentos.
    Armazena o resultado em `is_grounded` e incrementa `hallucination_retries`
    para que o router possa quebrar o loop sem nova chamada LLM.
    """
    logger.info("🔬 [check_hallucination] Verificando fundamentação...")

    current_retries = state.get("hallucination_retries", 0)

    # Sem documentos (rota direta): sempre considerado fundamentado
    if not state.get("documents"):
        logger.info("   → Sem documentos — pulando verificação")
        return {"is_grounded": True, "hallucination_retries": current_retries + 1}

    llm = get_llm_grader()
    structured_llm = llm.with_structured_output(HallucinationCheck)

    context = "\n\n---\n\n".join(
        doc.page_content for doc in state["documents"]
    )

    system_prompt = (
        "Você é um verificador de fundamentação para sistemas RAG. "
        "Dado um conjunto de documentos e uma resposta gerada, avalie se "
        "TODAS as afirmações da resposta estão suportadas pelos documentos.\n\n"
        "Responda 'yes' se a resposta está fundamentada nos documentos, "
        "'no' se contém afirmações não presentes nos documentos."
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Documentos:\n{context}\n\nResposta gerada:\n{generation}"),
    ])

    chain = prompt | structured_llm
    result: HallucinationCheck = chain.invoke({
        "context": context,
        "generation": state["generation"],
    })

    grounded = result.grounded == "yes"
    logger.info(f"   → Fundamentada: {grounded}")

    return {
        "is_grounded": grounded,
        "hallucination_retries": current_retries + 1,
    }


# =============================================================================
# NÓ 8: CHECK ANSWER QUALITY — Verificação de Qualidade
# =============================================================================

def check_answer_quality(state: RAGState) -> dict:
    """
    Verifica se a resposta realmente resolve a pergunta do usuário.
    Armazena o resultado em `is_quality_ok` para que o router não
    precise fazer uma segunda chamada LLM.
    """
    logger.info("✅ [check_answer_quality] Verificando qualidade da resposta...")

    llm = get_llm_grader()
    structured_llm = llm.with_structured_output(AnswerQuality)

    system_prompt = (
        "Você avalia se uma resposta resolve adequadamente a pergunta do usuário. "
        "A resposta deve ser informativa, específica e diretamente relacionada à pergunta.\n\n"
        "Responda 'yes' se a resposta resolve a pergunta, 'no' se é incompleta ou evasiva."
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Pergunta: {question}\n\nResposta: {generation}"),
    ])

    chain = prompt | structured_llm
    result: AnswerQuality = chain.invoke({
        "question": state["question"],
        "generation": state["generation"],
    })

    resolves = result.resolves == "yes"
    logger.info(f"   → Resolve a pergunta: {resolves}")
    return {"is_quality_ok": resolves}


# =============================================================================
# FUNÇÕES DE ROTEAMENTO CONDICIONAL
# =============================================================================

def route_by_query(state: RAGState) -> Literal["retrieve", "generate_direct"]:
    """Roteia baseado na decisão do query_router."""
    if state["route"] == "vectorstore":
        return "retrieve"
    return "generate_direct"


def route_after_grading(state: RAGState) -> Literal["generate", "rewrite_query"]:
    """
    Após o grading:
    - Se há documentos relevantes → gera a resposta
    - Se não há documentos OU limite de tentativas atingido → reescreve a query
    """
    retries = state.get("retries", 0)

    if state["documents"]:
        logger.info("   → Documentos relevantes encontrados, gerando resposta")
        return "generate"

    if retries >= MAX_RETRIES:
        logger.info(f"   → Max retries ({MAX_RETRIES}) atingido, gerando com contexto vazio")
        return "generate"

    logger.info(f"   → Sem docs relevantes (tentativa {retries + 1}/{MAX_RETRIES}), reescrevendo")
    return "rewrite_query"


def route_after_hallucination_check(state: RAGState) -> Literal["check_answer_quality", "generate"]:
    """
    Após a verificação de alucinação:
    - Lê `is_grounded` salvo pelo nó check_hallucination (sem nova chamada LLM)
    - Usa `hallucination_retries` para garantir um máximo de MAX_RETRIES regenerações
    """
    is_grounded = state.get("is_grounded", True)
    hall_retries = state.get("hallucination_retries", 0)

    if is_grounded:
        logger.info("   → Resposta fundamentada ✅")
        return "check_answer_quality"

    if hall_retries >= MAX_RETRIES:
        logger.warning(
            f"   → Max retries de alucinação ({MAX_RETRIES}) atingido — "
            "aceitando resposta mesmo sem fundamentação completa"
        )
        return "check_answer_quality"

    logger.info(f"   → Alucinação detectada (tentativa {hall_retries}/{MAX_RETRIES}), regenerando...")
    return "generate"


def route_after_quality_check(state: RAGState) -> Literal["__end__", "rewrite_query"]:
    """
    Após verificação de qualidade:
    - Lê `is_quality_ok` salvo pelo nó check_answer_quality (sem nova chamada LLM)
    - Se resolve → finaliza
    - Se não resolve E há retries E rota é vectorstore → reescreve e rebusca
    """
    if state.get("is_quality_ok", True):
        logger.info("   → Resposta satisfatória, finalizando ✅")
        return "__end__"

    retries = state.get("retries", 0)
    if retries >= MAX_RETRIES:
        logger.warning(
            f"   → Max retries ({MAX_RETRIES}) atingido — "
            "finalizando mesmo sem qualidade ideal"
        )
        return "__end__"

    if state.get("route") == "vectorstore":
        logger.info("   → Resposta insatisfatória, tentando nova busca...")
        return "rewrite_query"

    return "__end__"

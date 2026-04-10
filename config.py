"""
config.py — Configuração centralizada do Agentic RAG.

Carrega variáveis do .env e instancia os clientes compartilhados:
- LLMs (Groq): um para geração e um mais leve para grading/routing
- Embeddings: via LM Studio (mesmo modelo usado na criação dos embeddings)
- Qdrant: vector store com a collection hands_on_llm_book
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

# Carrega as variáveis de ambiente do arquivo .env
load_dotenv()


# =============================================================================
# CONFIGURAÇÕES (lidas do .env com defaults seguros)
# =============================================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://192.168.68.111:1234/v1")
LM_STUDIO_API_KEY = os.getenv("LM_STUDIO_API_KEY", "lm-studio")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-qwen3-embedding-4b")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "hands_on_llm_book")

LLM_GENERATION_MODEL = os.getenv("LLM_GENERATION_MODEL", "openai/gpt-oss-120b")
LLM_GRADER_MODEL = os.getenv("LLM_GRADER_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")

RETRIEVER_TOP_K = int(os.getenv("RETRIEVER_TOP_K", "5"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))


# =============================================================================
# FÁBRICAS DE CLIENTES (com cache para reutilização eficiente)
# =============================================================================

@lru_cache(maxsize=1)
def get_llm_generation() -> ChatGroq:
    """LLM principal para geração de respostas — modelo mais capaz."""
    return ChatGroq(
        model=LLM_GENERATION_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.0,  # Determinístico para RAG
        max_retries=2,
    )


@lru_cache(maxsize=1)
def get_llm_grader() -> ChatGroq:
    """LLM leve para grading e routing — mais rápido e barato."""
    return ChatGroq(
        model=LLM_GRADER_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.0,
        max_retries=2,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    """
    Embeddings via LM Studio — DEVE ser o mesmo modelo usado para criar
    a collection hands_on_llm_book (text-embedding-qwen3-embedding-4b).
    """
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_base=LM_STUDIO_BASE_URL,
        openai_api_key=LM_STUDIO_API_KEY,
        check_embedding_ctx_length=False,  # Evita validação de limite de tokens da OpenAI
    )


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Cliente Qdrant conectado ao servidor local."""
    return QdrantClient(url=QDRANT_URL)


@lru_cache(maxsize=1)
def get_vector_store() -> QdrantVectorStore:
    """Vector Store Qdrant com a collection do livro."""
    return QdrantVectorStore(
        client=get_qdrant_client(),
        embedding=get_embeddings(),
        collection_name=QDRANT_COLLECTION,
    )

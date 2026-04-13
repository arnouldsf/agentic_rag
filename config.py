"""
config.py — Configuração centralizada do Agentic RAG.

Carrega variáveis do .env e instancia os clientes compartilhados:
- LLMs (LiteLLM Proxy): um para geração e um mais leve para grading/routing
- Embeddings: via LM Studio (mesmo modelo usado na criação dos embeddings)
- Qdrant: vector store com a collection hands_on_llm_book
- Langfuse: handler de observabilidade (uma instância por requisição)
"""

import os
from functools import lru_cache
from typing import Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from qdrant_client import QdrantClient

# Carrega as variáveis de ambiente do arquivo .env
load_dotenv()


# =============================================================================
# CONFIGURAÇÕES (lidas do .env com defaults seguros)
# =============================================================================

# LiteLLM Proxy
LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000")
LITELLM_API_KEY = os.getenv("LITELLM_API_KEY", "")

# Embeddings via LiteLLM Proxy
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# Qdrant
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "hands_on_llm_book")

# Modelos LiteLLM
LLM_GENERATION_MODEL = os.getenv("LLM_GENERATION_MODEL", "azure_ai/gpt-oss-120b")
LLM_GRADER_MODEL = os.getenv("LLM_GRADER_MODEL", "gpt-4.1-nano")

# RAG
RETRIEVER_TOP_K = int(os.getenv("RETRIEVER_TOP_K", "5"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

# Langfuse
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "http://localhost:3000")


# =============================================================================
# FÁBRICAS DE CLIENTES (com cache para reutilização eficiente)
# =============================================================================

@lru_cache(maxsize=1)
def get_llm_generation() -> ChatOpenAI:
    """LLM principal para geração de respostas — roteado via LiteLLM Proxy."""
    return ChatOpenAI(
        model=LLM_GENERATION_MODEL,
        base_url=LITELLM_BASE_URL,
        api_key=LITELLM_API_KEY,
        temperature=0.0,  # Determinístico para RAG
        max_retries=2,
    )


@lru_cache(maxsize=1)
def get_llm_grader() -> ChatOpenAI:
    """LLM leve para grading e routing — mais rápido e barato."""
    return ChatOpenAI(
        model=LLM_GRADER_MODEL,
        base_url=LITELLM_BASE_URL,
        api_key=LITELLM_API_KEY,
        temperature=0.0,
        max_retries=2,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    """Embeddings via LiteLLM Proxy — roteado para text-embedding-3-small."""
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_base=LITELLM_BASE_URL,
        openai_api_key=LITELLM_API_KEY,
        check_embedding_ctx_length=False,
    )


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Cliente Qdrant conectado ao servidor local."""
    return QdrantClient(url=QDRANT_URL, port=QDRANT_PORT)


@lru_cache(maxsize=1)
def get_vector_store() -> QdrantVectorStore:
    """Vector Store Qdrant com a collection do livro."""
    return QdrantVectorStore(
        client=get_qdrant_client(),
        embedding=get_embeddings(),
        collection_name=QDRANT_COLLECTION,
    )


def get_langfuse_handler(
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> CallbackHandler:
    """
    Cria um novo CallbackHandler do Langfuse por requisição.

    Não usa @lru_cache para garantir um trace isolado por chamada —
    cada invocação do grafo terá seu próprio span rastreável no Langfuse.
    """
    get_client()
    callback_handler = CallbackHandler(trace_context={
        "session_id": session_id,
        "user_id": user_id,
    })
    return callback_handler

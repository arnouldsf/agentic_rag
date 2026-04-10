# 🤖 Agentic RAG — LangGraph + Groq + Qdrant

Sistema de **Retrieval-Augmented Generation Agêntico** que combina as melhores abordagens do mercado:

| Técnica | O que faz |
|---|---|
| **Adaptive RAG** | Classifica a query e roteia para RAG ou resposta direta |
| **Corrective RAG (CRAG)** | Avalia e filtra documentos irrelevantes, reescreve queries ruins |
| **Hallucination Check** | Garante que a resposta está ancorada nos documentos |
| **Quality Check** | Verifica se a resposta realmente resolve a pergunta |

## 🏗️ Arquitetura

```
START → query_router
          │
          ├─ direct → generate_direct → END
          │
          └─ vectorstore
               ↓
            retrieve (Qdrant)
               ↓
          grade_documents ─── irrelevant → rewrite_query ─┐
               │                                           │
               │ relevant                                  └─ retrieve (loop max 3x)
               ↓
            generate (Groq gpt-oss-120b)
               ↓
          check_hallucination ─── hallucinated → generate (retry)
               │
               │ grounded
               ↓
          check_answer_quality ─── not resolved → rewrite_query ─┐
               │                                                  │
               │ resolved                                         └─ retrieve (loop)
               ↓
              END
```

## 🛠️ Tecnologias

- **LangGraph**: Orquestração do grafo agêntico
- **Groq `openai/gpt-oss-120b`**: Geração de respostas
- **Groq `meta-llama/llama-4-scout-17b-16e-instruct`**: Grading/routing (mais rápido)
- **Qdrant**: Vector store com a collection `hands_on_llm_book`
- **LM Studio `text-embedding-qwen3-embedding-4b`**: Embeddings

## 🚀 Como usar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Configurar variáveis de ambiente

Edite o arquivo `.env` com suas chaves:

```env
GROQ_API_KEY=sua_chave_groq
LM_STUDIO_BASE_URL=http://192.168.68.111:1234/v1
QDRANT_URL=http://localhost:6333
```

### 3. Smoke test do grafo

```bash
python -m graph.graph "O que são embeddings e como eles funcionam?"
```

### 4. Iniciar a API

```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Documentação interativa: http://localhost:8000/docs

## 📡 Endpoints

### `POST /chat/stream` — Streaming SSE

```bash
curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "O que são transformers?"}'
```

Eventos SSE retornados:
- `rag_started` — início
- `query_routed` — decisão de roteamento
- `documents_retrieved` — docs recuperados do Qdrant
- `documents_graded` — docs filtrados pelo grader
- `query_rewritten` — query reescrita (se necessário)
- `answer_generated` — resposta gerada
- `hallucination_check` — verificação de alucinação
- `quality_check` — verificação de qualidade
- `rag_finished` — **resposta final com fontes**
- `error` — erro (se houver)

### `POST /chat` — Síncrono

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "O que é fine-tuning?"}'
```

### `GET /health` — Health check

```bash
curl http://localhost:8000/health
```

## 📁 Estrutura do Projeto

```
agentic_rag/
├── .env                  # Variáveis de ambiente
├── config.py             # Configuração centralizada (LLMs, Qdrant, Embeddings)
├── api.py                # FastAPI com streaming SSE
├── requirements.txt      # Dependências
├── graph/
│   ├── __init__.py
│   ├── state.py          # RAGState (TypedDict)
│   ├── nodes.py          # Todos os nós do grafo
│   └── graph.py          # Compilação do StateGraph
└── tools/
    └── __init__.py
```

## 🔧 Configurações avançadas

No arquivo `.env`:

```env
# Número de documentos recuperados por busca
RETRIEVER_TOP_K=5

# Máximo de tentativas de reescrita + rebusca
MAX_RETRIES=3

# Modelos
LLM_GENERATION_MODEL=openai/gpt-oss-120b
LLM_GRADER_MODEL=meta-llama/llama-4-scout-17b-16e-instruct
```

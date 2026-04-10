# Open WebUI — Agentic RAG Pipeline

## O que é este arquivo?

Este é o **Pipe** do Open WebUI que conecta a interface de chat ao **Agentic RAG** 
(LangGraph + Groq + Qdrant) que criamos.

## Como instalar no Open WebUI

### Opção 1 — Upload direto (recomendado)

1. Acesse o Open WebUI → **Admin Panel** → **Functions** → **Pipelines**
2. Clique em **"Upload Pipeline"**
3. Faça upload do arquivo `agentic_rag_pipeline.py`

### Opção 2 — Copiar e colar

1. Acesse **Admin Panel** → **Functions** → **New Function**
2. Cole o conteúdo de `agentic_rag_pipeline.py`
3. Salve como `agentic_rag_pipeline`

## Configurações (Valves)

Após instalar, configure as **Valves** no painel Admin:

| Valve | Padrão | Descrição |
|---|---|---|
| `RAG_API_URL` | `http://host.docker.internal:8000` | URL da API do Agentic RAG |
| `SHOW_RAG_STEPS` | `true` | Exibir etapas do grafo em tempo real |
| `SHOW_SOURCES` | `true` | Exibir páginas do livro usadas como fonte |
| `REQUEST_TIMEOUT` | `300` | Timeout em segundos |

### ⚠️ Sobre a URL da API

- **Open WebUI em Docker + API na máquina host:** use `http://host.docker.internal:8000`
- **Ambos na mesma máquina (sem Docker):** use `http://localhost:8000`

## Como iniciar a API antes de usar

```bash
cd /home/asferreira/langgraph/agentic_rag
conda run -n arnould uvicorn api:app --host 0.0.0.0 --port 8000
```

## O que o pipeline exibe no chat

Com `SHOW_RAG_STEPS = true`, cada etapa do grafo é mostrada em tempo real:

```
🤖 Agentic RAG iniciado...

📚 Rota: Consultando o livro Hands-On LLMs...

🔍 Retrieval: 5 documento(s) encontrado(s) (páginas: 29, 30, 101, 398, 399)

✅ Grading: 5 documento(s) relevante(s) (páginas: 29, 30, 101, 398, 399)

🔬 Hallucination check: Verificando fundamentação...

✅ Quality check: Verificando qualidade da resposta...

---

[resposta gerada aqui]

---
📚 Fontes do livro Hands-On Large Language Models:
- Página 29: ...
- Página 30: ...
```

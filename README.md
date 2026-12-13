# 🧩 myAgent

**A free, runnable starter for production-style Agentic AI + Enterprise RAG.**
Spin up a LangGraph agent and a RAG pipeline over sample data in one command —
no messing with your local Python, model-agnostic, with your own API key.

> Built and maintained by [AgenticX AI Labs](https://useagenticx.com) — production-grade
> agentic AI, enterprise RAG, and MCP for enterprises. Not toy demos.

---

## ✨ What's inside
- **`src/rag_example.py`** — a real Enterprise RAG pipeline: chunk → embed → retrieve → answer with citations, over the markdown in [`data/`](./data).
- **`src/agent_example.py`** — a LangGraph ReAct agent that grounds answers using a `search_handbook` tool (extend it into supervisors, multi-step workflows, and MCP tools).
- **`src/app.py`** — a FastAPI service exposing `/rag` and `/agent`.
- **Model-agnostic** — switch between **Google Gemini (free tier)**, **OpenAI**, **Anthropic**, **DeepSeek**, or **Alibaba Cloud Model Studio (Bailian)** with one env var.
- **`docker compose up`** — runs the whole thing with no local Python setup.

## 🚀 Quickstart

### Option A — Docker (recommended, zero local setup)
```bash
cp .env.example .env      # then add your key (free Gemini key works great)
docker compose up --build
# → http://localhost:8000
```

### Option B — Local Python
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env      # add your key
uvicorn src.app:app --reload
```

### Try it
```bash
curl localhost:8000/health

curl -X POST localhost:8000/rag \
  -H 'Content-Type: application/json' \
  -d '{"question":"How does enterprise RAG differ from simple Q&A?"}'

curl -X POST localhost:8000/agent \
  -H 'Content-Type: application/json' \
  -d '{"question":"Using the handbook, explain how MCP connects AI to tools."}'
```

Or run the examples directly:
```bash
python -m src.rag_example "What is agentic AI?"
python -m src.agent_example "Compare single-agent vs multi-agent systems"
```

## 🔑 Get a free API key
Google Gemini (free tier is plenty): https://aistudio.google.com/apikey → put it in `.env` as `GOOGLE_API_KEY`.
Prefer OpenAI/Anthropic? Set `LLM_PROVIDER=openai|anthropic` and the matching key.

### DeepSeek / Bailian configuration

DeepSeek and Bailian use OpenAI-compatible APIs. For DeepSeek chat plus Bailian
embeddings, configure `.env` as follows:

```env
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=your-deepseek-key
EMBED_PROVIDER=bailian
DASHSCOPE_API_KEY=your-bailian-key
EMBED_MODEL=text-embedding-v4
```

To use Bailian for both chat and RAG, set `LLM_PROVIDER=bailian` and optionally
`LLM_MODEL=qwen-plus`. Set `BAILIAN_BASE_URL` if your Bailian workspace uses a
dedicated compatible-mode endpoint.

## 🧠 Add your own data
Drop `.md` files into [`data/`](./data) and restart — they're chunked, embedded, and
retrievable automatically. Swap `InMemoryVectorStore` for pgvector/Pinecone/Weaviate
when you go to production.

## 🏗️ From starter to production
This repo is the on-ramp. Shipping AI to production means evals, security,
access control, cost/latency control, and reliable orchestration. That's what we do.

- 📚 **Go deeper with the books:** https://useagenticx.com/ebooks (Claude Code Mastery, Enterprise RAG, LangGraph & more)
- 🧰 **Free AI tools & prompt library:** https://useagenticx.com/tools
- 💬 **Want us to build it with you?** Free 30-min strategy call: https://useagenticx.com/contact

## 🤝 Contributing
Issues and PRs welcome — new examples, providers, and connectors especially.

## 📄 License
MIT © 2026 Amol Katkade / AgenticX AI Labs. See [LICENSE](./LICENSE).

---

⭐ If this saved you time, a star helps other builders find it.

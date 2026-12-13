"""FastAPI service exposing the RAG + agent examples.

Start with docker (`docker compose up`) or locally:
  uvicorn src.app:app --reload

Then:
  curl localhost:8000/health
  curl -X POST localhost:8000/rag   -H 'Content-Type: application/json' -d '{"question":"What is enterprise RAG?"}'
  curl -X POST localhost:8000/agent -H 'Content-Type: application/json' -d '{"question":"Explain MCP using the handbook"}'
"""
import json
import logging
from pathlib import Path
from typing import Literal
import os

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .rag_example import answer as rag_answer
from .agent_example import run as agent_run, stream as agent_stream

app = FastAPI(title="myAgent", version="0.1.0")#创建 FastAPI 服务实例，名字 myAgent；`app =`：把这个服务实例赋值给变量 `app`，后面所有 `@app.post`、`@app.get` 都是挂载在这个 app 上
WEB_DIR = Path(__file__).resolve().parent.parent / "static"#算出 static 文件夹的绝对路径，后面读取聊天 html 页面；现在没用
logger = logging.getLogger(__name__)#创建日志对象，用来打印日志、捕获异常。


class Query(BaseModel):#不传id,现在没用
    question: str


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class AgentChatRequest(BaseModel):#basemodel**用来规范数据结构的模板类型**。
    content: str
    history: list[HistoryMessage] = Field(default_factory=list, max_length=6)
    conversationId: int | None = None  #这个字段可以不传、可以是 null，如果请求里不带这个字段，就自动赋值为 None


@app.get("/", include_in_schema=False)
def chat_page():
    """Serve the small built-in chat page."""
    return FileResponse(WEB_DIR / "index.html")#html页面接口，现在没用


@app.get("/health")
def health():
    return {"ok": True, "service": "my-agent"}#`/health` 只是单独的检测接口，**不参与问答流转**。


@app.get("/config")
def config():
    """Return non-sensitive model information for the chat page."""
    chat_provider = os.getenv("LLM_PROVIDER", "google").lower()
    embed_provider = os.getenv("EMBED_PROVIDER", "google").lower()
    chat_defaults = {
        "google": "gemini-flash-latest",
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-sonnet-latest",
        "deepseek": "deepseek-chat",
        "bailian": "qwen-plus",
    }
    embed_defaults = {
        "google": "models/gemini-embedding-001",
        "openai": "text-embedding-3-small",
        "bailian": "text-embedding-v4",
    }
    return {
        "chat": {"provider": chat_provider, "model": os.getenv("LLM_MODEL", chat_defaults.get(chat_provider, "unknown"))},
        "embedding": {"provider": embed_provider, "model": os.getenv("EMBED_MODEL", embed_defaults.get(embed_provider, "unknown"))},
    }#依旧无关


@app.post("/rag")
def rag(q: Query):
    return {"answer": rag_answer(q.question)}#测试


@app.post("/agent")
def agent(q: Query, request: Request):
    return {
        "answer": agent_run(
            q.question,
            request.headers.get("authorization"),
            request.headers.get("tenant-id"),
        )
    }#测试


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"#是把字典序列化成 JSON 字符串，再套上 SSE 协议的 `data:` 前缀 + 双换行，做成一条 SSE 事件。


@app.post("/agent/chat/stream")
def stream_agent(q: AgentChatRequest, request: Request):
    """Spring Boot-facing SSE endpoint with per-request user credentials."""
    authorization = request.headers.get("authorization")
    tenant_id = request.headers.get("tenant-id")
    history = [(message.role, message.content) for message in q.history]

    def events():
        try:
            for content in agent_stream(q.content, authorization, tenant_id, history=history):
                yield _sse_event({"type": "delta", "content": content})
            yield _sse_event({"type": "done", "conversationId": q.conversationId})
        except Exception:
            logger.exception("Agent stream failed")
            yield _sse_event({"type": "error", "message": "Agent processing failed."})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

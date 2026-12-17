"""FastAPI endpoints for the myAgent ERP assistant."""
import json
import logging
from pathlib import Path
from typing import Literal
import os

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .knowledge_base import answer_from_knowledge_base
from .chat_agent import run_agent, stream_agent

app = FastAPI(title="myAgent", version="0.1.0")  #创建 FastAPI 服务实例，名字 myAgent；`app =`：把这个服务实例赋值给变量 `app`，后面所有 `@app.post`、`@app.get` 都是挂载在这个 app 上
WEB_DIR = Path(__file__).resolve().parent.parent / "static"  # 内置聊天页 static/index.html 所在的目录。
logger = logging.getLogger(__name__)  #创建日志对象，用来打印日志、捕获异常。


# 内置网页接口 /rag、/agent 的请求体，接收单轮问题。
class Query(BaseModel):
    question: str


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]#限制只能是 `user` 或者 `assistant`，别的值直接校验报错
    content: str = Field(min_length=1)#内容字符串最短长度为 1，不能是空串


# 主链路请求体，由 Spring Boot 转发当前消息和可选历史。
class AgentChatRequest(BaseModel):
    content: str
    history: list[HistoryMessage] = Field(default_factory=list, max_length=6)
    conversationId: int | None = None  #这个字段可以不传、可以是 null，如果请求里不带这个字段，就自动赋值为 None


@app.get("/", include_in_schema=False)
def chat_page():
    """Serve the small built-in chat page."""
    return FileResponse(WEB_DIR / "index.html")  # 浏览器访问 / 时返回内置聊天页。


# 健康检查，供部署或本机排查时单独调用。
@app.get("/health")
def health():
    return {"ok": True, "service": "my-agent"}


@app.get("/config")
def config():
    """Return non-sensitive model information for the chat page."""
    # static/index.html 加载时调用 /config，显示对话模型和向量模型。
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
    }


@app.post("/rag")
def rag(q: Query):
    return {"answer": answer_from_knowledge_base(q.question)}  # 内置聊天页的 RAG 模式。


@app.post("/agent")
def agent(q: Query, request: Request):
    # 内置聊天页的 Agent 模式，整段答复一次返回。
    return {
        "answer": run_agent(
            q.question,
            request.headers.get("authorization"),
            request.headers.get("tenant-id"),
        )
    }


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"  #是把字典序列化成 JSON 字符串，再套上 SSE 协议的 `data:` 前缀 + 双换行，做成一条 SSE 事件。


# Vue → Spring Boot → Python 的聊天入口，使用 SSE 逐段返回结果。
@app.post("/agent/chat/stream")
def stream_chat(q: AgentChatRequest, request: Request):
    """Spring Boot-facing SSE endpoint with per-request user credentials."""
    authorization = request.headers.get("authorization")
    tenant_id = request.headers.get("tenant-id")
    history = [(message.role, message.content) for message in q.history]

    def events():
        try:
            for content in stream_agent(q.content, authorization, tenant_id, history=history):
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


#history=history
#从 **Pydantic 模型对象列表 `list[HistoryMessage]`** → 转换成 **元组列表 `list[tuple]`**。
#- 转换前：每个元素是对象，要 `.role`、`.content` 取值
#- 转换后：每个元素是 `(role, content)` 元组，刚好适配下游 agent 组装消息的写法
#然后把这个转换完成的元组列表，通过 `history=history` 传给 `stream_agent`。


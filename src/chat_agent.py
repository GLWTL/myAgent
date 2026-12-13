"""ERP chat agent with business tools, knowledge retrieval and conversation history."""
import os
import sys

import httpx

from langchain_core.messages import AIMessageChunk
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from .model_config import get_chat, to_text
from .erp_fulfillment_skill import build_fulfillment_tools, fulfillment_instructions
from .knowledge_base import build_retriever


@tool
def search_knowledge_base(query: str) -> str:
    """Search the myAgent knowledge base for information relevant to the query."""
    retriever = build_retriever()
    docs = retriever.invoke(query)
    return "\n\n".join(f"[{d.metadata.get('source')}] {d.page_content}" for d in docs) or "No results found."  #     检索知识库


def _query_dict_type_exists(
    type_code: str, authorization: str | None, tenant_id: str | None
) -> str:
    """Query the Spring Boot dictionary endpoint with request-scoped credentials."""
    token = authorization or os.getenv("SPRING_API_TOKEN")
    tenant_id = tenant_id or os.getenv("SPRING_TENANT_ID")
    if not token:
        return "Spring Boot query is not authenticated: no Authorization header was forwarded."
    if not tenant_id:
        return "Spring Boot query is not configured: no tenant-id header was forwarded."

    authorization_value = token if token.lower().startswith("bearer ") else f"Bearer {token}"

    base_url = os.getenv("SPRING_BASE_URL", "http://127.0.0.1:48080").rstrip("/")
    try:
        response = httpx.get(
            f"{base_url}/admin-api/system/dict-type/page",
            params={"type": type_code, "pageNo": 1, "pageSize": 10},
            headers={"Authorization": authorization_value, "tenant-id": tenant_id},
            timeout=10.0,
        )
        response.raise_for_status()
        payload = response.json()
    except httpx.HTTPStatusError as exc:
        return f"Spring Boot dictionary query failed with HTTP {exc.response.status_code}."
    except (httpx.HTTPError, ValueError) as exc:
        return f"Spring Boot dictionary query failed: {exc}."

    if payload.get("code") not in (0, "0"):
        return f"Spring Boot returned an error: {payload.get('msg') or payload.get('code')}."

    data = payload.get("data") or {}
    items = data.get("list") or []
    total = data.get("total", len(items))
    if not items or total == 0:
        return f"Dictionary type '{type_code}' does not exist in the live system (total: 0)."
    return f"Dictionary type '{type_code}' exists in the live system (total: {total})."


def build_check_dict_type_tool(authorization: str | None, tenant_id: str | None):
    """Create a Tool bound to one incoming Spring Boot request's credentials."""

    @tool
    def check_dict_type_exists(type_code: str) -> str:
        """Check whether a dictionary type exists in the live Spring Boot system.

        Use this for questions about the current existence of a dictionary type,
        not for general explanations of dictionary concepts.
        """
        return _query_dict_type_exists(type_code, authorization, tenant_id)

    return check_dict_type_exists


SYSTEM_PROMPT = (
    "You are myAgent, a helpful work assistant. Use the search_knowledge_base tool to ground "
    "your answers in the knowledge base whenever relevant. Be concise and cite sources. "
    "Use check_dict_type_exists when the user asks whether a dictionary type currently "
    "exists in the business system. Treat its result as live data. "
    "Use prior conversation messages only when relevant to the current request. "
    "Resolve references such as the same order from history, prefer explicitly supplied "
    "details in the latest request, and query tools again for current business data. "
    "Always identify yourself only as myAgent. Reply in Simplified Chinese by default, "
    "unless the user explicitly asks for another language."
)


# 网页单轮问答和 Spring Boot 流式聊天共用的 Agent 构建方法。
def _build_agent(authorization: str | None = None, tenant_id: str | None = None):
    tools = [
        search_knowledge_base,
        build_check_dict_type_tool(authorization, tenant_id),
        *build_fulfillment_tools(authorization, tenant_id),
    ]
    return create_react_agent(get_chat(), tools, prompt=f"{SYSTEM_PROMPT}\n\n{fulfillment_instructions()}")


# 内置网页的 /agent 接口和命令行共用，等待完整回答后一次返回。
def run_agent(question: str, authorization: str | None = None, tenant_id: str | None = None) -> str:
    agent = _build_agent(authorization, tenant_id)
    result = agent.invoke({"messages": [("user", question)]})
    return to_text(result["messages"][-1].content)


# 主链路使用的流式执行方法，接收最近的对话历史。
def stream_agent(
    question: str,
    authorization: str | None = None,
    tenant_id: str | None = None,
    *,
    history: list[tuple[str, str]] | None = None,
):
    """Yield the final model answer as it is generated, for an SSE endpoint."""
    agent = _build_agent(authorization, tenant_id)
    messages = [*(history or []), ("user", question)]
    for chunk, _metadata in agent.stream({"messages": messages}, stream_mode="messages"):
        if isinstance(chunk, AIMessageChunk):
            content = to_text(chunk.content)
            if content:
                yield content


# 用 python -m src.chat_agent 在命令行执行一次 Agent 问答。
if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "什么是 ERP 订单履约？"
    print(run_agent(question))

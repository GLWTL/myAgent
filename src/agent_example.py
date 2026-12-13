"""A tiny but real LangGraph agent.

A ReAct-style agent that can call a `search_handbook` tool (backed by the RAG
retriever) to ground its answers. This is the multi-agent / tool-use starting
point you can extend into supervisors, multi-step workflows, and MCP tools.

Run:  python -m src.agent_example "Compare enterprise RAG vs simple Q&A using the handbook"
"""
import os
import sys

import httpx

from langchain_core.messages import AIMessageChunk
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from .config import get_chat, to_text
from .erp_fulfillment_skill import build_fulfillment_tools, fulfillment_instructions
from .rag_example import build_retriever


@tool
def search_handbook(query: str) -> str:
    """Search the myAgent knowledge base for information relevant to the query."""
    retriever = build_retriever()
    docs = retriever.invoke(query)
    return "\n\n".join(f"[{d.metadata.get('source')}] {d.page_content}" for d in docs) or "No results found."#     检索知识库 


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


SYSTEM = (
    "You are myAgent, a helpful work assistant. Use the search_handbook tool to ground "
    "your answers in the knowledge base whenever relevant. Be concise and cite sources. "
    "Use check_dict_type_exists when the user asks whether a dictionary type currently "
    "exists in the business system. Treat its result as live data. "
    "Use prior conversation messages only when relevant to the current request. "
    "Resolve references such as the same order from history, prefer explicitly supplied "
    "details in the latest request, and query tools again for current business data. "
    "Always identify yourself only as myAgent. Reply in Simplified Chinese by default, "
    "unless the user explicitly asks for another language."
)


def _build_agent(authorization: str | None = None, tenant_id: str | None = None):
    tools = [
        search_handbook,
        build_check_dict_type_tool(authorization, tenant_id),
        *build_fulfillment_tools(authorization, tenant_id),
    ]
    return create_react_agent(get_chat(), tools, prompt=f"{SYSTEM}\n\n{fulfillment_instructions()}")


def run(question: str, authorization: str | None = None, tenant_id: str | None = None) -> str:
    agent = _build_agent(authorization, tenant_id)
    result = agent.invoke({"messages": [("user", question)]})
    return to_text(result["messages"][-1].content)                                                  #独立测试接口，这里用不到


def stream(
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


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Using the handbook, explain how MCP helps connect AI to tools."
    print(run(q))
#本地命令行测试，只调用 `run()`，和流式没关系
#只有在终端直接跑 `python -m src.agent_example "xxx"` 才会执行；Java 调用流式接口的时候，                     这段完全不跑。
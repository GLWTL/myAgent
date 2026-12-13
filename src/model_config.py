"""Model-agnostic provider config.

Set ``LLM_PROVIDER`` in .env to google, openai, anthropic, deepseek, or
bailian. DeepSeek and Alibaba Cloud Model Studio (Bailian) both expose an
OpenAI-compatible API, so they use the existing ``langchain-openai`` package.
"""
import os
from dotenv import load_dotenv

load_dotenv()


# 流式 Agent、普通 Agent 和 RAG 问答共用的对话模型配置。
def get_chat(temperature: float = 0.3):
    provider = os.getenv("LLM_PROVIDER", "google").lower()
    model = os.getenv("LLM_MODEL")
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model or "gemini-flash-latest", temperature=temperature)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model or "gpt-4o-mini", temperature=temperature)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model or "claude-3-5-sonnet-latest", temperature=temperature)
    if provider == "deepseek":
        from langchain_openai import ChatOpenAI  #导入 LangChain 的 ChatOpenAI，因为 DeepSeek 兼容 OpenAI 接口格式，直接复用这个类调用。
        return ChatOpenAI(
            model=model or "deepseek-chat",
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            temperature=temperature,
        )
    if provider == "bailian":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model or "qwen-plus",
            api_key=os.environ["DASHSCOPE_API_KEY"],
            base_url=os.getenv("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            temperature=temperature,
        )
    raise ValueError(
        f"Unknown LLM_PROVIDER '{provider}'. Use google, openai, anthropic, deepseek, or bailian."
    )


def to_text(content) -> str:  #统一清洗大模型返回内容，抹平不同模型返回格式的差异，输出纯文字。
    """Normalise an LLM message `.content` (str, or a list of content parts) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict):
                out.append(part.get("text", ""))
        return "".join(out).strip()
    return str(content)


# 知识库入库和查询共用的向量模型配置。
def get_embeddings():
    # Anthropic has no embeddings API, so embeddings default to Google.
    provider = os.getenv("EMBED_PROVIDER", "google").lower()
    if provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model="text-embedding-3-small")
    if provider == "bailian":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model=os.getenv("EMBED_MODEL", "text-embedding-v4"),
            api_key=os.environ["DASHSCOPE_API_KEY"],
            base_url=os.getenv("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            # Bailian's compatible endpoint accepts text strings, not the token-ID
            # arrays that OpenAIEmbeddings otherwise creates for OpenAI models.
            check_embedding_ctx_length=False,
        )
    raise ValueError(f"Unknown EMBED_PROVIDER '{provider}'. Use google, openai, or bailian.")

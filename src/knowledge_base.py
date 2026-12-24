"""Import and retrieve ERP and system knowledge with Milvus."""
import argparse
import os
import pathlib
from functools import lru_cache
from hashlib import sha256

from langchain_core.prompts import ChatPromptTemplate
from langchain_milvus import Milvus
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .model_config import get_chat, get_embeddings, to_text

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"  #定位到项目里的 `data` 文件夹，用来放 md 知识库文件
# Keep the chunk IDs of the handbook published under its original filename.
LEGACY_DOCUMENT_KEYS = {"handbook/业务操作手册.md": "handbook/字典管理知识库.md"}


# 导入知识库时读取本地 Markdown 文件和来源信息。
def _load_docs():
    texts, metas = [], []  #新建两个空列表，`texts`：存放文档正文内容。`metas`：存放对应文档的元信息（文件名、路径）
    for path in sorted(DATA_DIR.rglob("*.md")):
        texts.append(path.read_text(encoding="utf-8"))
        metas.append({"source": path.name, "path": path.relative_to(DATA_DIR).as_posix()})
    if not texts:
        raise RuntimeError(f"No .md files found under {DATA_DIR}")
    return texts, metas


def _milvus_store():  #**创建并返回一个 Milvus 向量库对象**，给入库、检索使用。
    return Milvus(
        embedding_function=get_embeddings(),
        collection_name=os.getenv("MILVUS_COLLECTION", "handbook"),
        connection_args={"uri": os.getenv("MILVUS_URI", "http://127.0.0.1:19530")},
        auto_id=False,
        consistency_level="Strong",
        index_params={"index_type": "AUTOINDEX", "metric_type": "COSINE", "params": {}},#自动选择索引；使用余弦相似度计算向量距离；不额外配置索引参数。
    )#它是 LangChain 对 Milvus 向量数据库的封装


# 知识库维护命令 --ingest 使用，向 Milvus 写入或更新文档分块。
def ingest_knowledge_base():  #知识库初始化 / 更新的流程，后续如果修改、新增 md 文件，**重新跑一次这个函数**，就会用 upsert 覆盖更新对应的向量。
    texts, metas = _load_docs()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    docs, ids = [], []
    for text, metadata in zip(texts, metas, strict=True):
        chunks = splitter.create_documents([text], metadatas=[metadata])
        document_key = LEGACY_DOCUMENT_KEYS.get(metadata["path"], metadata["path"])
        for index, chunk in enumerate(chunks):
            key = f"{document_key}:{index}"
            ids.append(sha256(key.encode("utf-8")).hexdigest())
            docs.append(chunk)
    if not docs:
        raise RuntimeError(f"No indexable text found under {DATA_DIR}")
    store = _milvus_store()
    if store.col is None:
        store.add_documents(docs, ids=ids)
    else:
        store.upsert(ids=ids, documents=docs)
    return len(docs)


# 共用检索器，由 Agent 的知识库工具和内置网页的 /rag 调用。
@lru_cache(maxsize=1)#只存一份，避免反复创建检索器
def build_retriever(k: int = 4):#取出相似度最高的 4 个片段。
    store = _milvus_store()
    if store.col is None:
        raise RuntimeError("Milvus collection is missing. Run python -m src.knowledge_base --ingest first.")
    return store.as_retriever(search_kwargs={"k": k})


# 内置聊天页的 /rag 接口使用这一模板，根据检索结果生成带来源的回答。
PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are myAgent, a helpful work assistant. Answer the question "
            "using ONLY the provided context. If the answer is not in the context, say you "
            "don't know. Cite the source filename(s) you used. Reply in Simplified Chinese "
            "by default, unless the user explicitly asks for another language.\n\nContext:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


# 内置网页的 /rag 接口和知识库命令行共用，检索后生成整段回答。
def answer_from_knowledge_base(question: str) -> str:
    retriever = build_retriever()
    docs = retriever.invoke(question)
    context = "\n\n".join(f"[{d.metadata.get('source')}]\n{d.page_content}" for d in docs)
    chain = PROMPT | get_chat()
    return to_text(chain.invoke({"context": context, "question": question}).content)


# 命令行入口，支持 --ingest 导入文档，也支持直接输入问题。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Import or query the ERP knowledge base.")
    parser.add_argument("--ingest", action="store_true", help="Import Markdown chunks into Milvus.")
    parser.add_argument("question", nargs="*")
    args = parser.parse_args()
    if args.ingest:
        print(f"Imported {ingest_knowledge_base()} chunks into Milvus.")
    else:
        question = " ".join(args.question) or "ERP 中如何估算订单缺货量？"
        print(answer_from_knowledge_base(question))

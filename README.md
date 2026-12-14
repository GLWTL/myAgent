# myAgent · ERP 订单履约助手

面向 ERP 订单和库存查询的对话助手。输入销售单号即可查询待出库量和仓库账面库存。当前仓缺货时，助手先报告缺口，等用户确认后再查备用仓，估算补缺后的剩余库存。

## 演示

1. 在芋道聊天验证台登录，发送「DEMO-SO-002 在演示仓库够发吗？」。
2. 助手查到待出库 6 件、演示仓库账面库存 3 件，询问是否查备用仓。
3. 回复「查」。备用仓账面有 8 件，补足 3 件后预计剩 5 件。

上述数字以配套 ERP 演示数据为例。助手使用当前登录用户和租户的权限查询实时数据，供货结果按账面库存估算。

## 项目结构

| 文件 | 职责 |
| --- | --- |
| `src/app.py` | FastAPI 应用，提供健康检查、问答和流式聊天接口 |
| `src/chat_agent.py` | LangGraph 会话、工具注册和回复生成 |
| `src/model_config.py` | 聊天模型与向量模型配置 |
| `src/knowledge_base.py` | Markdown 知识库导入和 Milvus 检索 |
| `src/erp_tools.py` | 调用芋道 ERP 的只读查询接口 |
| `src/erp_fulfillment_skill.py` | 履约查询协调和 Skill 加载 |
| `skills/erp-order-fulfillment/SKILL.md` | 缺货确认、分仓补缺和回复规则 |
| `data/handbook/业务操作手册.md` | 系统字典与 ERP 业务说明 |

## 本机启动

准备 Python 3.12、可访问的 Milvus 实例和模型 API Key。完整 ERP 演示还需要配套的芋道 Java 服务、Vue 聊天验证台，以及 MySQL 中的 ERP 演示数据。Python 使用当前请求转发的登录令牌和租户 ID 查询 ERP。

在项目根目录安装依赖：

```bash
python -m pip install -r requirements.txt
```

在项目根目录创建本地 `.env`。以下以阿里云百炼同时提供聊天模型和向量模型为例：

```dotenv
LLM_PROVIDER=bailian
EMBED_PROVIDER=bailian
DASHSCOPE_API_KEY=替换为自己的密钥
SPRING_BASE_URL=http://127.0.0.1:48080
MILVUS_URI=http://127.0.0.1:19530
```

导入 Markdown 知识库并启动 Python 服务：

```bash
python -m src.knowledge_base --ingest
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```

访问 `http://127.0.0.1:8000/health` 检查服务是否启动。修改手册后，重新执行导入命令更新 Milvus。

## 项目来源

Python 基础代码来自 [AgenticX Starter](https://useagenticx.com)，ERP 后端基于 [ruoyi-vue-pro](https://github.com/YunaiV/ruoyi-vue-pro)。本仓库保留原有的 [MIT 许可证](./LICENSE)。

配套的 Java 后端、Vue 3 聊天验证台和 ERP 演示 SQL 见 [芋道二次开发项目](https://github.com/GLWTL/ruoyi-vue-pro/tree/myagent-erp)。

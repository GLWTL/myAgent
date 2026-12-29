# myAgent · ERP 订单履约助手

myAgent 是一个 ERP 对话助手，可查询销售订单、核对仓库库存，也能从业务手册中查找业务规则。对未审核订单，助手可以预览订购量修改，并在用户确认后提交。

配套的 Spring Boot 后端、Vue 3 聊天页和 ERP 演示 SQL 见 [芋道二次开发项目](https://github.com/GLWTL/ruoyi-vue-pro/tree/myagent-erp)。

## 功能

| 功能 | 示例 |
| --- | --- |
| 查销售订单 | 「有哪些销售订单？」分页列出订单，同一订单里的重复商品名合并展示 |
| 截图查订单 | 上传一张或两张 ERP 截图，识别订单号后查明细或批量核对库存 |
| 查订单明细 | 「查 DEMO-SO-002 的明细」查看商品、订购量和出库进度 |
| 批量核查库存 | 「全部订单都够发吗？」按商品汇总多张订单的待出库量，同一份库存只计算一次 |
| 查备用仓补缺 | 主仓缺货时先询问，收到确认后再查备用仓，估算补缺后是否仍有缺口 |
| 修改订购量 | 指定未审核订单、商品和目标数量，核对预览后回复「确定」或「取消」 |
| 查询业务规则 | 「如何判断订单是否够发？」从 Markdown 业务手册检索相关说明 |

ERP 查询和修改沿用当前账号的登录身份与租户权限。库存核查使用 ERP 账面库存，补缺结果是估算。修改订购量由 Java 校验审核状态、权限和原数量，并重新计算订单金额。

## 演示

### 查缺货并核对备用仓

1. 在 myAgent 聊天页登录，发送「DEMO-SO-002 在演示仓库够发吗？」
2. 助手查到待出库 6 件、演示仓账面库存 3 件，询问是否查备用仓
3. 回复「查」。在初始演示数据中，备用仓有 8 件，补足 3 件后预计剩 5 件

### 修改未审核订单的订购量

1. 在 ERP 中准备一张未审核的销售订单
2. 在聊天页发送「把订单 <订单号> 的 <商品名> 订购量改为 2 件」
3. 核对助手展示的原数量和目标数量，在同一会话回复「确定」或「取消」

此操作需要配套 Java 后端提供 `PUT /admin-api/erp/sale-order/update-item-quantity`，登录账号需要销售订单查询和修改权限。

## 项目结构

| 文件 | 职责 |
| --- | --- |
| `src/app.py` | FastAPI 应用，提供健康检查、问答和流式聊天接口 |
| `src/chat_agent.py` | LangGraph 会话、工具注册和回复生成 |
| `src/model_config.py` | 聊天模型与向量模型配置 |
| `src/knowledge_base.py` | Markdown 知识库导入和 Milvus 检索 |
| `src/order_screenshot.py` | 用 PaddleOCR 提取单号，并通过 ERP 接口核验 |
| `src/erp_tools.py` | ERP 订单列表、明细和仓库库存查询 |
| `src/erp_fulfillment_skill.py` | 履约查询协调和 Skill 加载 |
| `src/erp_order_quantity.py` | 订购量预览、确认以及调用 Java 修改接口 |
| `skills/erp-order-fulfillment/SKILL.md` | 订单分页、跨订单汇总、缺货与备用仓补缺规则 |
| `data/handbook/业务操作手册.md` | 系统字典与 ERP 业务说明 |

## 本机启动

准备 Python 3.12、可访问的 Milvus 实例和模型 API Key。完整 ERP 演示还需要配套的芋道 Java 服务、Vue 聊天页，以及 MySQL 中的 ERP 演示数据。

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

访问 [健康检查](http://127.0.0.1:8000/health) 确认服务启动。修改手册后，重新执行导入命令更新 Milvus。

## 订单截图查询

在 Python 环境中额外安装 OCR 依赖。

```bash
python -m pip install -r requirements-ocr.txt
```

使用包含截图接口的 Java 后端和 Vue 聊天页。点击输入框旁的图片按钮，选择 1 至 2 张 PNG 或 JPEG 截图，每张不超过 2 MB。可以只发截图查看订单，也可以附问「这些订单一起发，库存够吗？」。

PaddleOCR 在 Python 服务端运行，首次识别会下载模型文件。识别支持演示订单号 `DEMO-SO-002` 和芋道生成的 `XSDD` 销售订单号。只有核验通过的订单号会交给聊天模型。配套 Java 后端会在问答完成后把截图保存到会话记录，供当前用户重新打开会话时查看。已有 Java 数据库可再次执行 [会话建表 SQL](https://github.com/GLWTL/ruoyi-vue-pro/blob/myagent-erp/sql/mysql/langchain-chat-memory.sql) 补齐截图附表。

## 项目来源

Python 基础代码来自 [AgenticX Starter](https://useagenticx.com)，ERP 后端基于 [ruoyi-vue-pro](https://github.com/YunaiV/ruoyi-vue-pro)。本仓库保留原有的 [MIT 许可证](./LICENSE)。

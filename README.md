# 企业知识库问答（RAG 最小完整项目）

- 仓库地址：https://github.com/youdan-wang/rag-demo
- 技术栈：FastAPI · LangChain · Chroma · 豆包模型（火山方舟） · text2vec-base-chinese
- 对应岗位：AI 应用工程师 / 大模型解决方案工程师
- 包含能力：大模型 API 接入、RAG 检索、文档上传入库、缓存、引用溯源、相关度兜底（防硬编）、流式输出、FastAPI 后端接口

## 效果截图

连续追问：先问一线城市，再问「那其他城市呢」，模型能接上指代，答案下方带耗时、相关度和阈值，被拦住的问法会标黄。

![多轮问答](docs/screenshot-chat.png)

引用溯源：点开「查看引用」能看到命中的原文片段、所属文件和各自的相似度分数。

![引用溯源](docs/screenshot-citations.png)

## 一、目录结构

```
D:\rag-demo\
├── app\
│   ├── main.py          # 接口入口：演示页面、上传文档、提问、健康检查
│   ├── rag.py            # RAG 核心：切分、向量化、检索、问答
│   ├── config.py         # 配置：模型 key、地址、模型名、embedding 方式
│   └── requirements.txt  # 依赖清单
├── docs\                 # 放 TXT / PDF / Word 原始文档（上传的文件也存这里）
├── data\chroma_db\       # 向量库本地存储（自动生成）
├── models\               # 本地 embedding 模型/缓存（自动生成）
├── .venv\                # 本机已装好的虚拟环境（Python 3.12）
├── 启动.bat              # 双击启动，自动打开浏览器
├── 填APIKey.bat          # 双击后粘贴 API Key，自动写进 config.py
├── 停止.bat              # 双击停掉 8000 端口上的服务
└── README.md
```

## 二、怎么跑起来

### 最快方式：双击 `启动.bat`
会自动打开 http://localhost:8000 ，页面上传文档、提问、看引用来源，一条龙。

### 命令行方式
```bat
cd /d D:\rag-demo
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```
- 演示页面：http://localhost:8000
- 接口文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/health

首次运行不用再装依赖，虚拟环境已经建好（依赖清单见 `app/requirements.txt`）。
换电脑重建环境：
```bat
D:\anaconda3\python.exe -m venv .venv
.venv\Scripts\python.exe -m pip install -r app\requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 三、配置模型（提问要用）

双击 `填APIKey.bat`，按提示粘贴 API Key（接口地址和模型名直接回车就用 DeepSeek 默认值），
脚本会把三项写进 `app\config.py`，然后双击 `启动.bat` 重启即可。

也可以直接改 `app\config.py` 这三行：

```python
API_KEY = "sk-xxxxxx"
BASE_URL = "https://api.deepseek.com/v1"   # 兼容 OpenAI 协议即可
MODEL_NAME = "deepseek-chat"
```

也可以不改文件，用环境变量覆盖（优先级更高）：
```
set RAG_API_KEY=sk-xxxxxx
set RAG_BASE_URL=https://api.deepseek.com/v1
set RAG_MODEL_NAME=deepseek-chat
```
不填 key 时，服务能正常启动、能上传入库，但提问会返回“还没有填写 API_KEY”的明确提示。

常见服务填法：

| 服务 | BASE_URL | MODEL_NAME |
|---|---|---|
| DeepSeek | https://api.deepseek.com/v1 | deepseek-flash |
| 豆包（方舟） | https://ark.cn-beijing.volces.com/api/v3 | 方舟控制台里的 Model ID，如 doubao-seed-2-1-pro-260628 |
| 通义千问（百炼） | https://dashscope.aliyuncs.com/compatible-mode/v1 | qwen-plus |
| Kimi | https://api.moonshot.cn/v1 | moonshot-v1-8k |
| 本地 Ollama | http://localhost:11434/v1 | qwen2.5:7b（key 随便填） |

## 四、接口说明

| 接口 | 方法 | 作用 |
|---|---|---|
| / | GET | 演示页面（上传 + 多轮对话 + 引用） |
| /health | GET | 健康检查，返回 embedding 方式、模型名、知识库片段数、门槛、历史轮数上限 |
| /upload | POST | 上传 txt/pdf/docx 并切分入库，返回切分段数 |
| /ask | POST | 基于知识库问答，返回答案 + 引用片段 + 相关度分数 + 是否命中缓存；支持 `history` |
| /ask_stream | POST | 同上，但用 SSE 流式返回：`meta`（引用与分数）→ 多个 `delta`（逐字文本）→ `done`（完整答案）；支持 `history` |

多轮请求体长这样（`history` 不是必填，不传就是单轮）：

```json
{
  "question": "那其他城市呢？",
  "history": [
    {"role": "user", "content": "一线城市住宿标准是多少？"},
    {"role": "assistant", "content": "一线城市每晚不超过 500 元。"}
  ]
}
```

调用示例：
```bat
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d "{\"question\":\"一线城市住宿标准是多少？\"}"
```

## 五、向量化（embedding）三种模式

`config.py` 里的 `EMBEDDING_MODE`：

| 模式 | 行为 | 适合场景 |
|---|---|---|
| auto（默认） | 有本地模型目录就用本地；否则试镜像下载；失败自动降级内置算法 | 日常演示 |
| local | 强制用 `shibing624/text2vec-base-chinese` 真模型 | 要求语义精度的正式演示 |
| offline | 内置字符 n-gram 哈希向量，不联网、秒启动 | 完全没网、只想跑通流程 |

不同模式用不同 collection（`kb_offline` / `kb_hf` / `kb_hf-local`），互不干扰，换模式不用删库。

## 六、相关度门槛：检索不到就不回答（防硬编）

只靠 prompt 说“不要编造”并不可靠，所以在前置环节加一道闸：检索回来的片段要过相似度门槛，**全都不过就直接回“资料里没有”，不调用大模型**（省 token，也不会出现瞎编）。

配置在 `app/config.py`：

```python
TOP_K = 3                                        # 取最相关的 3 段
SIM_THRESHOLD = float(os.getenv("RAG_SIM_THRESHOLD", "0.35"))   # 相关度门槛
```

分数是问题向量和片段向量的余弦相似度（0~1），在 `_retrieve()` 里自己算，不依赖向量库的距离换算，含义统一、可直接解释。

门槛取 0.35 是用本机模型实测出来的（示例文档：差旅费报销 + 加班管理）：

| 问题 | 最相关片段分数 | 判定 |
|---|---|---|
| 员工出差住宿能报多少钱 | 0.62 | 通过 |
| 晚上加班有补贴吗 | 0.60 | 通过 |
| 出差补贴每天多少钱 | 0.60 | 通过 |
| 一线城市住宿标准是多少 | 0.47 | 通过 |
| Python 怎么读取一个文件 | 0.32 | 拦下 |
| 量子计算机的原理是什么 | 0.31 | 拦下 |
| 红烧肉怎么做才好吃 | 0.26 | 拦下 |
| 今天合肥天气怎么样 | 0.21 | 拦下 |

所以 0.35 落在“无关 0.21~0.32”和“相关 0.47~0.62”之间。

要注意它拦不住**同领域但资料没写**的问题（比如问“年终奖怎么发”，和加班/差旅制度字面同属人事领域，分数能到 0.47），这类靠 prompt 层兜：模型会明确回“根据现有资料无法回答”。两层一起用，才是比较实际的防幻觉做法。

## 七、流式输出（首字快）

`/ask_stream` 用 SSE 逐字推，页面上的答案一个字一个字蹦出来。本机实测（`doubao-seed-2-2-turbo`）：

- 首字 **1.51 秒**，整段 **1.67 秒**
- 被门槛拦下的问题 **0.22 秒**就返回（没调模型）
- 重复提问命中缓存 **0.00 秒**

演示页底部会显示「首字 x 秒 · 整段 x 秒 · 相关度 x（阈值 y） · 缓存命中」，这三个数就是演示时最有说服力的东西。

自己用 curl 测流式：

```bat
curl -N -X POST http://localhost:8000/ask_stream -H "Content-Type: application/json" -d "{\"question\":\"出差补贴每天多少钱？\"}"
```

## 八、多轮追问（半句话也能接上）

前端把最近 3 轮问答放在 `history` 里一起发过来（`MAX_HISTORY_TURNS` 可调），后端做两件事：

1. **检索改写**：追问经常只说半句（"那其他城市呢"），单拿这半句去检索抓不到东西。做法是把上一轮用户问题拼在当前问题前面一起检索，指代就有上下文了。拼起来的串只用于检索、不用于生成，不会污染答案。
2. **上下文进 prompt**：历史作为独立一段放进 prompt，并明确标注"仅用于理解指代关系，其中的数字和结论不作为回答依据"，防止模型把上一轮答案当资料重复引用。

另外缓存键把历史也算进去了，同一个问题在不同上下文里不会串答案。

实测（示例文档：差旅费报销 + 加班管理）：

| 第一轮 | 追问 | 结果 |
|---|---|---|
| 一线城市住宿标准是多少 | 那其他城市呢？ | 其他城市每晚不超过 **400 元** |
| 周末加班需要提前申请吗 | 那调休要在多久内用掉？ | **3 个月内**（1:1 兑换调休） |
| 一线城市住宿标准是多少 → 那其他城市呢 | 那出差补贴给多少？ | 每人每天 **80 元**，无需票据 |

同一个半句"那其他城市呢"，不带给历史时相关度只有 0.38、答案勉强能出来；带上历史后相关度 0.51、定位到具体条款。这就是上下文对检索的实际作用。

## 九、本次在原始工程上修的坑

原压缩包里的代码直接跑会起不来，已修复：

1. `from langchain.text_splitter import ...` —— langchain 新版已拆包，改为 `langchain_text_splitters`。
2. `from langchain.embeddings import HuggingFaceEmbeddings` —— 改为 `langchain_huggingface`。
3. `from langchain_community.document_loaders import DocxLoader` —— 这个类不存在，Word 解析改为 `Docx2txtLoader`，并补装 `docx2txt`。
4. `requirements.txt` 缺 `python-multipart` —— FastAPI 的文件上传（`UploadFile`）必须依赖它，补上。
5. 上传目录 `./docs` 是相对路径，从别的目录启动会写错位置 —— 改为固定到工程根目录。
6. embedding 强依赖 HuggingFace 联网下载，国内经常拉不动 —— 增加镜像 + 内置离线算法三级降级。
7. 顺手加了 `/` 演示页面和 `/health` 健康检查，演示时不用只靠 Swagger。
8. 上传目录万一被安全软件锁成只读，会自动退到系统临时目录继续入库，接口不会直接报 500。
9. 同一份文档重复上传会先删掉旧片段，知识库不会越传越乱。

## 九、对应岗位要求

| JD 要求 | 本项目对应实现 |
|---|---|
| 大模型 API 接入 | config.py + rag.py 调用聊天接口 |
| 检索增强 RAG | 向量库 + 相似度检索 + 带资料问答 |
| 工具/知识库沉淀 | docs 目录入库，可复用文档模板 |
| 缓存控成本 | 相同问题命中缓存，不重复调模型（缓存键含对话历史，不会串答案） |
| 防幻觉 | 相关度门槛拦掉无关问题 + prompt 约束没依据就说不回答 |
| 体验优化 | SSE 流式输出，首字 1.5 秒；演示页实时显示耗时与相关度 |
| 多轮对话 | 历史 + 检索改写，半句追问能接上 |
| 后端工程 | FastAPI 接口、异常处理、返回结构化结果 |
| 可讲给客户 | 答案带引用来源，能说明依据来自哪份文档 |

## 十、发布到 GitHub（推到仓库前必做）

`app/config.py` 里有你的真实 API Key，**.gitignore 已把它排除**，仓库里只放 `app/config.example.py` 作模板。别人 clone 后自己复制一份改名即可。

仓库里不放的东西（都在 .gitignore 里）：`.venv/`（虚拟环境，几百 MB）、`models/`（向量模型 390 MB）、`data/`（向量库）、`boot.log`、`app/config.py`。

一键发布包已经打好：`D:\rag-demo\发布包\rag-demo-源码.zip`（只含源码，几十 KB，可直接拖到网页上传）。

- **有 Git 的方式**：`git init` → `git add .` → `git commit -m "RAG demo"` → 关联远程仓库 → `git push`
- **没有 Git 的方式**：GitHub 网页新建仓库 → 点「uploading an existing file」→ 把 zip 解压后的文件全部拖进去 → Commit

## 十一、后续可补强（面试加分项）

1. 重排序：检索结果再加一层 rerank 模型提升准确度。
2. 并发与限流：异步处理、接口限流。
3. 日志与监控：记录每次调用 token 数、耗时、成本。
4. 私有化部署：本地 vLLM/Ollama 跑开源模型（`app\local_ollama_example.py` 已有雏形）。
5. 前端页面：把 `main.py` 里的演示页做成独立前端工程。
6. 评测集：攒 20~30 条「问题 → 标准答案」，改切分参数或换模型后跑一遍看准确率变化（有这套东西，面试时说服力最强）。
7. 权限与多知识库：按部门分库、按用户过滤可见文档。

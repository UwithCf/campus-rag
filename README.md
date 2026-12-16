# campus-rag · 校园知识库问答助手

> 把学生手册、教务文件变成能对话的知识库。检索 + 大模型回答 + 引用溯源；核心检索**零第三方依赖**（PDF 解析可选 pypdf，AI 回答需外部 API）。
>
> 郑州工程技术学院 · 人工智能与信息工程学院 · 大二实践项目

[![GitHub](https://img.shields.io/badge/GitHub-UwithCf%2Fcampus--rag-181717?logo=github)](https://github.com/UwithCf/campus-rag)
[![Gitee](https://img.shields.io/badge/Gitee-shi--yuanxiang%2Fcampus--rag-C71D23?logo=gitee)](https://gitee.com/shi-yuanxiang/campus-rag)
[![CI](https://github.com/UwithCf/campus-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/UwithCf/campus-rag/actions/workflows/ci.yml)

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-core%200-success)
![Coverage](https://img.shields.io/badge/coverage-100%25%20branch%20(campus_rag)-brightgreen)
![Recall](https://img.shields.io/badge/Recall%405-100%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

> 上面三个是**真实**徽章：仓库地址就是本仓库，CI 徽章直接读 GitHub Actions
> 的运行结果，测试或 lint 挂了它会自己变红。所以这里不再放「tests 454 passed」
> 这类写死数字的徽章——测试数每加一个就得手动改，很快就变成谎报。
> 当前真实数量看 CI 页面，或本地跑 `python -m unittest discover -s tests`。
>
> 仓库**双托管**：GitHub 为主（CI、Issues），Gitee 为国内镜像，两边代码与标签保持同步。
>
> 姊妹项目：[booking-system](https://github.com/UwithCf/booking-system) —— 校园自习室预约系统（并发控制、线上演示）。

## 项目简介

学校的规定散落在学生手册、教务通知和各种 Word 文档里，想查“奖学金要什么条件”“考试作弊怎么处理”，往往要翻半天。

campus-rag 是一个**面向校园文档的 RAG（检索增强生成）问答助手**。当前 v0.9.0 已完成完整链路：

- 支持 `.txt` / `.md` / `.docx`（全部标准库实现）/ `.pdf`（可选依赖 `pypdf`）
  真接学校文档时：扫描件 PDF 没有文字层，会明确提示需要 OCR 而不是静默失败
- 按段落和条款切分，章节标题自动跟随正文，避免把一条规定拆散
- 中文单字 + bigram 分词，手写 BM25 完成关键词召回
- 手写 LSA（TF-IDF + 幂迭代 SVD）做语义召回，RRF 融合两路排名
- **查询改写**：把“挂科”“换专业”等口语自动补成“不及格”“转专业”等正式表述
- **多轮追问**：“那一周以上呢”能继承上一轮话题，Web / CLI 都支持
- **置信度提示与严格拒答**：检索结果附 HIGH / LOW / NONE 三档置信度；默认只有完全没有检索结果才直接拒答，`--strict` / API `strict` 下 `NONE` 直接拒答、不调用模型
- 接入任意 OpenAI Chat Completions 兼容的大模型，生成带 `[1] [2]` 引用编号的回答
- 零依赖 Web 界面，检索 / AI 回答双模式，显示耗时、改写与置信度提示
- 全部单元测试通过（`campus_rag` 包语句与分支覆盖率均为 100%，由 CI 守住）+ 30 题标准评测 + 15 题口语评测，混合检索 MRR@5 达到 0.983
- 自带性能基准：28 个片段下混合检索单次查询约 0.17 ms，叠加置信度评估约 0.23 ms
- LSA 索引可落盘缓存，二次启动 20~44 倍加速（随语料规模提升）
- **核心检索与 Web 全程零第三方依赖**，clone 下来就能跑；PDF 解析可选 `pypdf`，AI 回答需外部 API

## 效果演示

检索模式：显示检索耗时，口语问题会自动扩展同义词。

![Web 界面 · 检索](docs/ui.jpg)

AI 模式：基于检索片段生成回答，逐条展示引用来源。

![Web 界面 · AI 回答](docs/ui-ai.jpg)

命令行检索，口语问题会自动改写：

```text
$ python main.py "挂科了还能顺利毕业吗" --hybrid --top-k 2

问题：挂科了还能顺利毕业吗
查询改写：不及格 补考 重修
检索到 2 个相关片段（BM25 + LSA 混合检索 + 查询改写）：

[1] 学生手册节选.txt · 片段 5 · 融合得分 32.52
    第五条 课程考核成绩由平时成绩和期末考试成绩综合评定。 总评成绩不及格的，应当参加补考； 补考仍不及格的，应当重修。

[2] 教务常见问题.txt · 片段 5 · 融合得分 32.52
    问：补考和重修有什么区别？ 答：补考是针对期末总评不及格学生安排的免费考试，只有一次机会； 补考仍不及格则需要重修，重修需要重新学习和参加考试。
```

启用大模型后的回答模式（v0.5 历史实测输出；原模型 `glm-4.5-flash` 已于 2026-01-30 下线，现可改用 `glm-4.7-flash`）：

```text
$ python main.py "补考和重修有什么区别" --answer --hybrid --top-k 2

回答：
补考是针对期末总评不及格学生安排的免费考试，只有一次机会[1]；补考仍不及格则需要重修，
重修需要重新学习和参加考试[1]。总评成绩不及格的，应当参加补考；补考仍不及格的，应当重修[2]。

依据：
[1] 教务常见问题.txt · 片段 5 · 融合得分 32.79
    问：补考和重修有什么区别？ 答：补考是针对期末总评不及格学生安排的免费考试，只有一次机会； 补考仍不及格则需要重修，重修需要重新学习和参加考试。
[2] 学生手册节选.txt · 片段 5 · 融合得分 32.26
    第五条 课程考核成绩由平时成绩和期末考试成绩综合评定。 总评成绩不及格的，应当参加补考； 补考仍不及格的，应当重修。
```

## 快速开始

要求：Python 3.12+（3.10 已于 2026-10 停止安全支持），核心功能不需要 `pip install` 任何东西。

> 需要读 PDF 时再装可选依赖：`pip install pypdf`。学校发布的学生手册大多是 PDF，
> 但扫描件没有文字层，需要先做 OCR。不装 pypdf 也能正常使用 txt / md / docx。

```bash
# GitHub（主仓库，CI 在此运行）
git clone https://github.com/UwithCf/campus-rag.git
# Gitee 镜像（国内访问更快，代码与标签同步）
# git clone https://gitee.com/shi-yuanxiang/campus-rag.git
cd campus-rag

# 单次检索（BM25 + 查询改写）
python main.py "奖学金申请需要什么条件"

# 混合检索（BM25 + LSA + 查询改写），推荐
python main.py "挂科了还能顺利毕业吗" --hybrid

# 关闭查询改写，只用原始问句检索
python main.py "挂科了还能顺利毕业吗" --hybrid --no-expand

# 交互模式：支持追问（“那一周以上呢”），输入 new 换话题，q 退出
python main.py --hybrid

# 混合检索 + 索引缓存：第二次启动直接读盘，不重算 LSA
python main.py "挂科了还能顺利毕业吗" --hybrid --cache-dir .cache

# Web 界面（浏览器打开 http://127.0.0.1:8000）
python main.py --web --hybrid
```

交互模式下可以直接追问，不用重复上一轮的主题：

```text
问题> 请假三天谁批
问题> 那一周以上呢
结合上文：那一周以上呢 请假三天谁批
```

把自己的资料（`.txt` / `.md` / `.docx`）放进 `data/` 即可，支持子目录。切分长度和返回条数可以调整：

```bash
python main.py "考试作弊怎么处理" --top-k 5 --chunk-size 400 --hybrid
```

### 脚本调用（JSON 输出）

加 `--json` 可以让检索或回答结果直接输出为 JSON，方便写脚本、接其他程序或做自动化评测。
JSON 模式下 stdout 只有 JSON 本身，人类可读的标题和空行都不会混进去。

```bash
python main.py "奖学金申请需要什么条件" --hybrid --json
```

```json
{
  "question": "奖学金申请需要什么条件",
  "mode": "hybrid+expand",
  "results": [
    {
      "text": "第四章 奖学金与助学金\n第九条 学校设立国家奖学金、国家励志奖学金、校级奖学金等。……",
      "source": "学生手册节选.txt",
      "index": 9,
      "score": 32.786885245901644
    }
  ]
}
```

`--answer --json` 会额外返回 `answer`、`sources`、`citations`（模型实际引用的编号）、
`invalid_citations`（越界的引用编号，正常应为空数组）和 `refused`（是否未调用模型直接拒答：
没有任何检索结果，或 `strict=True` 且置信度为 `NONE`）。
口语词被改写时输出里会多一个 `expanded_query` 字段；用 `--no-expand` 时该字段不出现。

两种模式都会带上置信度，可以直接用来决定要不要把结果展示给用户：

| 字段 | 取值 | 含义 |
|---|---|---|
| `confidence` | `high` / `low` / `none` | 资料对问题的支撑程度 |
| `confidence_label` | 中文标签 | 便于直接展示 |
| `confidence_reason` | 文本 | 判级依据，仅非 `high` 时出现 |

多轮追问时会多一个 `resolved_query`，表示实际用于检索的补全结果。

出错时 `--json` 也会输出 JSON（`{"error": "..."}`），并把退出码设为非 0，脚本可以直接判断。

### 启用 AI 回答

设置三个环境变量即可，兼容智谱、硅基流动、DeepSeek 等所有 OpenAI Chat Completions 协议的服务（模型名以服务商文档为准）。

以智谱当前免费模型 `glm-4.7-flash` 为例（2026-12-15 核对，模型名与免费额度以智谱官方模型页为准）：

```powershell
$env:CAMPUS_RAG_BASE_URL="https://open.bigmodel.cn/api/paas/v4"
$env:CAMPUS_RAG_API_KEY="你的密钥"
$env:CAMPUS_RAG_MODEL="glm-4.7-flash"

python main.py "奖学金申请需要什么条件" --answer --hybrid
python main.py --web --hybrid    # 重启后 "AI 回答" 标签会自动启用
```

> `glm-4.7-flash` 是智谱当前免费模型（截至 2026-12-15 核对；`glm-4.5-flash` 已下线并自动路由到 4.7）。模型名、免费额度与限流政策以官方文档为准。
> 硅基流动的配置示例：`https://api.siliconflow.cn/v1` + `Qwen/Qwen3-8B`。
> API Key 只放在环境变量里，不要写进代码，也不要提交到仓库。

## 项目结构

```text
campus-rag/
├── campus_rag/
│   ├── __init__.py    # 包版本号
│   ├── document.py    # txt / md / docx 解析；pdf 为可选依赖
│   ├── chunker.py     # 段落感知切分 + 重叠窗口
│   ├── bm25.py        # 中文分词 + BM25
│   ├── semantic.py    # 零依赖 LSA：TF-IDF + 幂迭代 SVD
│   ├── hybrid.py      # BM25 + LSA 双路召回 + RRF 融合
│   ├── query.py       # 查询改写 + 多轮追问补全
│   ├── confidence.py  # 置信度评估：判断资料够不够回答
│   ├── engine.py      # 加载 → 切分 → 建索引 → 检索
│   ├── llm.py         # OpenAI 兼容客户端（urllib 实现，带重试）
│   ├── rag.py         # 检索 → Prompt → 大模型 → 引用 / 多轮会话
│   ├── web.py         # 标准库 http.server Web 服务（含会话存储）
│   ├── wsgi.py        # PythonAnywhere / 通用 WSGI 适配层
│   ├── evaluation.py  # Recall@K / MRR / Hit@3 / nDCG 评测
│   ├── cli.py         # 命令行入口
│   └── static/
│       └── index.html # 零依赖前端（单文件 HTML/CSS/JS）
├── data/              # 示例文档（可替换成自己的资料）
│   └── README.md      # 示例数据说明
├── eval/
│   ├── questions.jsonl      # 30 道标准评测题
│   ├── questions_hard.jsonl # 15 道口语化评测题
│   ├── report.md            # BM25 评测报告
│   ├── report_hybrid.md     # 混合检索评测报告
│   ├── report_hard.md       # 混合检索 + 查询改写（口语题）
│   └── benchmark.md         # 索引构建 / 查询延迟基准
├── scripts/
│   ├── evaluate.py    # 一键跑评测（--hybrid / --expand）
│   └── benchmark.py   # 一键跑性能基准
├── tests/             # 单元测试（标准库 unittest / pytest 均可运行）
├── tools/
│   └── deploy_render.py  # 调 Render API 一键部署（可选）
├── docs/
│   ├── ui.jpg         # Web 检索界面截图
│   ├── ui-ai.jpg      # Web AI 回答截图
│   ├── DESIGN.md      # 架构、取舍、评测方法与面试讲法
│   ├── DEPLOY.md      # 云服务器部署清单
│   ├── DEPLOY_CLOUD.md # 免费云平台部署（含 PythonAnywhere WSGI）
│   └── images/
│       └── render-add-card.png
├── .github/
│   └── workflows/
│       └── ci.yml     # GitHub Actions：3.12 / 3.14 测试矩阵、覆盖率、lint、评测
├── main.py            # 项目入口
├── pythonanywhere_wsgi.py  # PythonAnywhere WSGI 入口（仓库根）
├── start-public.ps1   # 一键起本地服务 + SSH 公网隧道
├── requirements.txt   # 空（核心零依赖）
├── requirements-cloud.txt  # 云端额外装 pypdf
├── pyproject.toml     # ruff 配置（不引入运行时依赖）
├── render.yaml        # Render 部署配置
├── railway.json       # Railway 部署配置（构建器/启动/健康检查）
├── railpack.json      # Railway 构建器的依赖文件声明（见部署文档）
├── .gitignore         # 忽略缓存 / 本地环境文件
├── .python-version    # 云端 Python 版本（3.12）
├── Procfile           # Railway / Koyeb 启动声明
├── CHANGELOG.md       # 版本变更记录
└── LICENSE
```

## 技术方案

```text
  txt / md / docx
        │
        ▼
  document.py 解析
        │
        ▼
  chunker.py 切分（段落优先，300 字/片，60 字重叠）
        │
        ▼
  query.py 多轮上下文 → 查询改写（口语 → 正式表述）
        │
        ├──────────────────┐
        ▼                  ▼
  bm25.py 关键词召回   semantic.py LSA 语义召回
        └────────┬─────────┘
                 ▼
          hybrid.py RRF 融合
                 │
  问题 ──────────┴──▶ Top-K 片段
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
   检索模式：直接返回片段      confidence.py 置信度评估
                                  │
                    ┌─────────────┼──────────────┐
                    ▼             ▼              ▼
              没有任何检索结果   HIGH/LOW/NONE   strict=True 且 NONE
                    │          （默认宽松）           │
                    ▼             │                  ▼
                 直接拒答          ▼              直接拒答，不调模型
                            rag.py 拼 Prompt
                          （LOW/NONE 附低置信提示）
                                  │
                                  ▼
                       大模型 → 带引用回答
```

Web 界面通过 `/api/search` 和 `/api/ask` 调用同一套内核；没有配置 API Key 时，AI 标签自动禁用，只保留检索。`--hybrid` 在检索和 AI 两种模式下都生效。`/api/search` 使用无状态底层引擎，请求之间不共享、不污染追问上下文；只有 `/api/ask` 走会话与多轮。

| 接口 | 说明 |
|---|---|
| `GET /` | Web 界面 |
| `GET /api/health` | 文档数、片段数、检索模式、AI 是否就绪 |
| `GET /api/search?q=问题&k=5` | 无状态检索片段，返回得分、耗时与置信度；不读写会话上下文 |
| `POST /api/ask` | 请求体 `{"question": "..."}`（可选 `"strict": true` 或查询参数 `?strict=1`），走会话与多轮，返回带引用回答与置信度 |
| `POST /api/reset` | 清空 `X-Session-Id` 对应会话的多轮上下文 |

多轮对话靠请求头 `X-Session-Id` 区分会话：带 id 的会话按 id 保存（最多 64 条，超出时淘汰最久未使用的），同一会话的并发请求串行处理、互不串话；不带或空白 `X-Session-Id` 视为**匿名单轮请求**——每次请求独立、不缓存、不保留历史，不再共享 `__anonymous__` 会话。单个问题最多 500 字，请求体上限 64 KB（WSGI 入口同样按 `Content-Length` 在读取前拦截，超限不会整包读入内存）；`k` 会被限制在 1–10。

### 混合检索怎么做的？

BM25 靠字面词项匹配，问“挂科”不一定能召回写“不及格”的条款；纯向量检索又需要下载模型或引入依赖。v0.5 选择了一个折中方案：

1. **LSA 语义召回**：对片段做 TF-IDF，再用幂迭代求前 12 个右奇异向量，把词项映射到低维语义空间。不引入 numpy，也不下载预训练模型。
2. **RRF 融合**：BM25 和 LSA 各取一批候选，用 Reciprocal Rank Fusion 按排名融合，避免两种分数量纲不一致的问题。
3. **可退化**：语料太小、某个片段没有任何词项时，LSA 返回 0 分，RRF 自动退回 BM25 的结果，不会让检索崩掉。
4. **查询改写**：检索前把口语词补成文档里的正式表述，直接提升关键词召回；改写只追加、不删除原问题，最多补 6 个词。

### 查询改写：口语问题也能命中

学生不会照着手册的措辞提问。评测里 15 道口语题（“挂科了还能毕业吗”“学费不够能贷款吗”）专门用来暴露这个问题：

| 检索配置 | Recall@5 | MRR@5 | Top-1 | Hit@3 | nDCG@5 |
|---|---|---|---|---|---|
| BM25 | 93.3% | 0.889 | 86.7% | 93.3% | 0.897 |
| BM25 + 查询改写 | **100.0%** | **0.956** | **93.3%** | **100.0%** | **0.965** |
| BM25 + LSA | 93.3% | 0.889 | 86.7% | 93.3% | 0.897 |
| BM25 + LSA + 查询改写 | **100.0%** | **0.956** | **93.3%** | **100.0%** | **0.968** |

查询改写表按校园场景手写维护（28 组，例如 `挂科 → 不及格 / 补考 / 重修`），不调用外部模型，零成本、可解释、可随时扩充。在 30 道标准评测题上，改写不会让结果退化（MRR 仍为 0.983）。

一个值得记录的发现：**在口语题上，单纯加 LSA 并不能弥补“词不对”的鸿沟**——MRR 仍是 0.889、Top-1 86.7%，与纯 BM25 持平，没有提升。低维 LSA 在几十个片段的语料上容易把“补考”“贷款”“毕业”这类共现词混在一起，语义信号被噪声摊薄。查询改写先解决“词不对”的问题（MRR 提到 0.956），LSA 则在标准题上负责提升排序质量，两者分工不同、互不替代。nDCG 这一列还顺带暴露了一个细节：口语题上「LSA + 改写」的 nDCG（0.968）略高于「纯改写」（0.965），但 MRR 完全相同——说明 LSA 没把答案往前挪，只是把**其余相关片段**也排得更靠前了一点。这种差别只有 nDCG 看得见，Recall 和 MRR 都看不见。

> 附注：早期版本曾记录这里的 MRR 是 0.856，那是 LSA 词项顺序未固定、随机投影每次采样不同造成的假象。固定顺序后结果可复现，实测为 0.889。

### 知道什么时候该说“不知道”

这是这个项目里最花心思的一块。RAG 最危险的失败模式不是答错，而是**对着无关资料一本正经地编**。实测就很明显：

```text
Q: 图书馆几点关门          ← 语料里根本没有图书馆
A: 命中「第八条 辅修第二专业」,得分 32.787（与其他问题并列最高）
```

问题出在 RRF 融合：它只看名次不看相关性，任何片段只要在两路召回里都排第一，
融合分就恒等于 `2 × 1/(60+1) × 1000 = 32.787`。**这个分数无法回答“答得上来吗”**。

于是改用 BM25 的绝对分数来判断。但单一阈值都不够——实测两组信号区间完全重叠：

| 信号 | 库外最高 | 库内最低 | 能否分开 |
|---|---|---|---|
| 实义 bigram 覆盖率 | 60%（怎么申请入党） | 14%（宿舍能用电磁炉吗） | ❌ |
| BM25 原始分 | 13.07（宿舍能养猫吗） | 7.01（作弊会怎样） | ❌ |

最后的做法是组合判定，把结论分成三档而不是二值：

| 级别 | 含义 | 默认行为 | `strict=True` |
|---|---|---|---|
| `HIGH` | 资料充分 | 正常回答 | 正常回答 |
| `LOW` | 相关度偏低 | 回答，但提示模型“不确定就说无法确定” | 同左 |
| `NONE` | 无法支撑 | **仍然交给模型**，附强提示 | 直接拒答，不调模型 |

三档判定依据是 BM25 绝对下限（随语料规模缩放）、问题实义词是否出现在语料、以及 top1-top2 的 BM25 分差 gap；覆盖率（`coverage`）只作为诊断字段返回，不参与硬阈值判定。

**为什么默认不硬拦。** 我实测过：纯词汇信号无法可靠区分库内库外——

| 信号 | 库外最高 | 库内最低 |
|---|---|---|
| 实义 bigram 覆盖率 | 60% | 14% |
| 单字覆盖率 | 75% | 55% |
| top1 词项重合度 | 3/3 | 3/3 |

三组都重叠。硬拦会误伤真实用户，而误拒比误答更难被发现——用户只会以为系统没这个资料。
所以默认把最终判断交给看得懂语义的模型，`strict=True` 留给“对编造零容忍”的场景。

在 10 个库外 + 10 个库内 + 10 个真实口语提问上实测：**库内 0 误拒、真实提问 0 误拒**
（这是硬约束），库外 7 个判 NONE、其余 3 个为 LOW 或 HIGH。默认宽松下这 10 个库外问题都会交给模型，由 Prompt 的低置信提示和模型自己的规则兜底；`strict=True` 时 7 个 NONE 直接拒答、不调用模型。

入口：CLI 加 `--strict`（仅 `--answer` 生效）；Web/WSGI 的 `/api/ask` 支持 JSON 字段 `{"strict": true}` 或查询参数 `?strict=1`。

两个细节值得记一笔：

- **分数下限必须随语料规模缩放**。BM25 的 IDF 依赖语料大小，同样的满分命中，
  单文档语料只有 1.44 分、1400 片段能到 30 分。写死阈值会让小语料上所有问题都被拒。
- **虚词必须从覆盖率里剔除**。“怎么申请入党”的 bigram 里 `怎么`、`么申` 都能命中语料，
  覆盖率被抬到 60%，看起来像是能答。去掉疑问/语气词后降到 50%，才露出真实缺口。

### 多轮追问

“那一周以上呢”这种追问本身没有主语，直接检索会跑偏。做法很保守：把上一轮的
**用户原话**接在本轮追问前面再检索。

试过的其他方案都更差，一并记下来：从上一轮命中片段里挑“主题词”，会挑到跨词碎片
（`试与`、`二章`）或泛词（`学生`、`学校`）；按文档频率筛，则在这两种错误之间摇摆。
用户自己的问句才是意图最准确的载体。

一个容易踩的坑：**存的必须是用户原话，不能是补全后的结果**。否则下一轮会在上一轮的
补全内容上继续叠加，上下文一轮轮膨胀、话题越漂越远。这条写成了测试断言。

### 为什么手写 BM25，而不是直接上向量库？

1. **数据量小**：一个学校的手册和通知通常只有几百个片段，BM25 足够快、足够准。
2. **可解释**：每个结果都有明确的词项得分，方便调试“为什么没搜到”。
3. **核心零依赖**：不用装 numpy、chromadb、sentence-transformers，clone 即跑（PDF 可选 `pypdf`，AI 调用外部 API）。
4. **先理解边界，再补语义**：v0.4 用零依赖 LSA 补上了近义、共现召回；v0.5 又用查询改写补上口语鸿沟。如果以后数据量变大，可以再替换成 bge-m3 这类预训练 embedding（作为可选依赖）。

### 中文分词为什么用“单字 + bigram”？

中文没有空格。只用单字，噪声大；只用 bigram，“挂科”这类词在长句里容易切错。单字保证召回，bigram 提供语义，配合 IDF 自动压低“的、了、是”这类高频字的权重。不需要词典，也不需要下载模型。

## 检索评测

仓库里有 30 道标准题 + 15 道口语题，覆盖奖学金、考试、转专业、宿舍、选课、证明办理等场景。命中标准是返回片段包含答案关键词。

| 标准 30 题 | BM25 | BM25 + LSA | + 查询改写 |
|---|---|---|---|
| Recall@5 | 100.0% | 100.0% | 100.0% |
| MRR@5 | 0.967 | **0.983** | **0.983** |
| Top-1 命中率 | 93.3% | **96.7%** | **96.7%** |
| Hit@3 | 100.0% | 100.0% | 100.0% |
| nDCG@5 | 0.970 | **0.981** | **0.981** |

> `Hit@3` 看「正确答案有没有进前三」，`nDCG@5` 看「所有相关片段是不是都排在前面」。
> 标准题上 Top-1 只有 93.3%~96.7%，但 Hit@3 是 100%——说明没拿到第一的那两题，
> 答案片段仍然排在前三，属于「排序还能更好」而不是「没搜到」。这两种失败对用户
> 的体感完全不同，所以分开报。

```bash
# 纯 BM25 基线
python scripts/evaluate.py --k 5 --report eval/report.md

# 混合检索
python scripts/evaluate.py --k 5 --hybrid --report eval/report_hybrid.md

# 口语题 + 混合检索 + 查询改写
python scripts/evaluate.py --k 5 --hybrid --expand \
  --questions eval/questions_hard.jsonl --report eval/report_hard.md
```

`--report` 不填就只在终端打印指标、不落盘（避免随手跑一次就把上面这三份存档报告覆盖掉，模式不同的数字混进去很难发现）。

完整逐题结果见 [eval/report.md](eval/report.md)、[eval/report_hybrid.md](eval/report_hybrid.md) 和 [eval/report_hard.md](eval/report_hard.md)。这个评测集也是后续调优的基线：换分词、改切分、上向量检索，都先跑一遍再下结论。

## 性能基准

同一台机器（Windows 11 / Python 3.12 / 28 个片段）2026-12-15 实测，200 次查询取平均（示例值，受机器负载影响；复测以 `scripts/benchmark.py` 为准）：

| 检索器 | 平均延迟 | P95 | 约 QPS |
|---|---|---|---|
| BM25 | 0.06 ms | 0.08 ms | 16284 |
| LSA（仅语义） | 0.07 ms | 0.12 ms | 14474 |
| BM25 + LSA（RRF） | 0.20 ms | 0.28 ms | 5003 |
| BM25 + LSA + 查询改写 | 0.22 ms | 0.32 ms | 4466 |

索引构建：BM25 约 1.9 ms，LSA 约 152 ms，混合检索总计约 154 ms。LSA 的矩阵分解只在启动时做一次，
查询时只做一次投影和余弦计算。Web 接口在检索之外还要跑一次置信度评估，整体仍在 0.3 ms 量级。数据规模很小，绝对值受机器负载影响明显，仅用于同机对比，详见 [eval/benchmark.md](eval/benchmark.md)。

### LSA 索引缓存

LSA 的矩阵分解是启动时最贵的一步。`--web` 模式每次重启都要重算，语料变大后尤其明显。
缓存把 `basis`、`embeddings`、`idf` 落盘，第二次启动直接读取：

| 片段数 | 冷启动 | 命中缓存 | 加速 |
|---|---|---|---|
| 28 | 200 ms | 10 ms | 20x |
| 560 | 1.38 s | 34 ms | 41x |
| 1400 | 3.55 s | 81 ms | 44x |

缓存键覆盖**文本内容 + 全部影响结果的配置 + 版本号**，任何一项变了都会重建。缓存文件损坏、
字段缺失、片段数对不上、目录不可写，都会静默退回重新计算——缓存只是加速手段，不应该
让服务起不来。这些分支都有对应的单元测试。

入口是 `--cache-dir`，只有 `--hybrid` 才有 LSA 索引可缓存：

```bash
python main.py "挂科了还能顺利毕业吗" --hybrid --cache-dir .cache
```

目录不存在会自动创建，写不进去（只读盘、权限不足）就静默退回内存计算，不会让命令失败。

```bash
python scripts/benchmark.py --repeats 200 --report /tmp/benchmark.md
```

默认只打印不写文件；需要更新仓库基线时才显式传 `--report eval/benchmark.md`。

## 测试与开发验证

```bash
# 全部单元测试（标准库 unittest）
python -m unittest discover -s tests

# 覆盖率：只统计 campus_rag 包（语句 + 分支），CI 要求 100%
python -m pip install pytest pytest-cov
python -m pytest -q --cov=campus_rag --cov-branch --cov-fail-under=100
```

> 覆盖率范围只包含 `campus_rag` 包，不含 `main.py`、`scripts/`、`tools/` 和 `pythonanywhere_wsgi.py`。
> CI（`.github/workflows/ci.yml`）在 Python 3.12 与 3.14 上运行同样的测试与覆盖率门槛，并额外跑
> ruff 检查 / 格式检查、`scripts/evaluate.py` 评测和 `scripts/benchmark.py` 性能基准。

## 部署

本地演示：

```bash
python main.py --web --hybrid
```

### 公网地址（零注册、零绑卡）

仓库自带 `start-public.ps1`，一条命令同时起本地服务和公网隧道，拿到一个
`https://xxxx.app.lhr.life` 的 HTTPS 地址：

```powershell
powershell -ExecutionPolicy Bypass -File start-public.ps1
```

用 Windows 自带的 `ssh` 反向转发到 `localhost.run`，不装任何工具、不注册、
不绑卡。代价是**地址每次重启都变**，且**电脑必须开着**。

> 手动版：`ssh -T -o StrictHostKeyChecking=no -o UserKnownHostsFile=NUL -R 80:127.0.0.1:8000 nokey@localhost.run`
>
> 目标必须写 `127.0.0.1` 而不是 `localhost`——Windows 上 `localhost` 优先解析到
> IPv6 的 `::1`，而 Python 的 `HTTPServer` 只监听 IPv4，会导致公网侧
> `502 no tunnel`。这个坑已在脚本里修掉。

### 托管云平台

项目已做云平台适配——平台注入 `PORT` 时自动监听 `0.0.0.0`、处理 SIGTERM、
带 `/api/health` 健康检查。仓库里已有 `render.yaml`、`railway.json`、
`railpack.json` 和 `Procfile`，**不用改代码**：

| 平台 | 要绑卡 | 免费额度 | 说明 |
|---|---|---|---|
| Render | 官方称免费 Web 层无需信用卡（2026-12 检索；本机此前尝试时控制台要求添加支付方式，以实际页面为准） | 750 小时/月 | 休眠 15 分钟，冷启动 30~60 秒 |
| Railway | 不要（官方 Free 计划 2026-12 确认） | $5/月额度 | 官方写明 `No credit card required`；只连 GitHub，本仓库已镜像；配置已备但未在真实构建验证 |
| Koyeb | 新用户不再提供免费档 | — | 2026-02 并入 Mistral，仅旧免费/Starter 组织保留；新注册只能付费 |
| Zeabur | — | **已停服** | 2026-12-01 起停止服务、12-31 前全部关闭，**勿选** |
| PythonAnywhere | 不要 | 免费 Beginner 号（100 CPU 秒/天、512 MB 磁盘、1 个 Web App） | 固定 `*.pythonanywhere.com`，走仓库自带的 WSGI 入口；免费 Web App 闲置 1 个月到期，需续期；仅适合演示 |

复核日期：2026-12-15；外部平台免费政策与时限可能调整，以平台最新文档为准。实测结论：**只有储蓄卡时，现在有两条路**——SSH 隧道（上面那个，实测跑通、
地址随会话变）和 PythonAnywhere（免绑卡、固定域名，仓库已备好 WSGI 适配层；
免费 Web App 闲置 1 个月到期，到期前需登录控制台点击续期/重新启用）。Railway
官方也写明免绑卡并给固定域名，配置已备但没在真实构建里验证过。Render 官方
免费层说明称无需信用卡，但本机此前在控制台被要求添加支付方式，以实际页面为准；
Koyeb 新用户已无免费档；Zeabur 已停服；cloudflared 快速隧道在本机 DNS 不解析、
返回 530，不可用。

> PythonAnywhere 免费号出站白名单访问不了大模型 API，所以那边只能开检索模式
> （`/api/ask` 返回 503）。这是平台限制，不是部署失败。

WSGI 入口（`pythonanywhere_wsgi.py` / `campus_rag/wsgi.py`）的会话存储同样在进程内存里：
PythonAnywhere 免费号默认单 worker 没问题；如果平台配置了多个 worker，同一个 `X-Session-Id`
的请求会被分到不同进程、会话被拆分，需要单进程、粘性会话或外置存储——当前没有实现跨 worker 共享。

完整步骤（含各方案实测记录与自检命令）见 [docs/DEPLOY_CLOUD.md](docs/DEPLOY_CLOUD.md)。

### 自有服务器

需要反向代理与访问控制时见 [docs/DEPLOY.md](docs/DEPLOY.md)。不建议把没有任何
鉴权的 `http.server` 长期暴露到公网——免费平台演示完及时暂停。

> 部署后可以用 `/api/health` 的 `pdf` 字段确认 PDF 支持是否就绪。

## Roadmap

- [x] **v0 检索内核**：文档解析、段落切分、BM25、CLI、单元测试
- [x] **v1 大模型回答**：OpenAI 兼容客户端、Prompt 组装、引用溯源
- [x] **v2 混合检索**：零依赖 LSA + BM25 双路召回，RRF 融合
- [x] **v3 Web 界面**：零依赖前后端，检索 / AI 双模式
- [x] **v4 评测体系**：30 题评测集、Recall@K、MRR、逐题报告
- [x] **v0.5 查询改写**：口语同义词扩展，口语题 Recall@5 从 93.3% 提升到 100%
- [x] **v0.5 工程化**：性能基准、请求限长、耗时展示、部署文档
- [x] **v0.6 可复现性**：修复 LSA 词项顺序受哈希种子影响导致的排序漂移，新增引用校验与 CLI 测试
- [x] **v0.7 拒答与多轮**：置信度三档判定、多轮追问补全、LSA 索引缓存
- [ ] **更强的拒答**：引入轻量分类器替代阈值组合，进一步降低库外误判
- [ ] **可选向量后端**：接入 bge-m3 等预训练 embedding，与 LSA 做 A/B（可选依赖）
- [x] **固定公网域名**：SSH 隧道的地址每次重启都变；PythonAnywhere 免费号
  直接给 `*.pythonanywhere.com`（免费 Web App 闲置 1 个月到期，需在到期前登录
  控制台点击续期/重新启用），WSGI 入口已随 v0.8.1 提供，
  见 `docs/DEPLOY_CLOUD.md` 方案 G。仓库只提供配置模板与本地验证，**没有公开线上实例**，需自行部署。Railway 方案 C 的配置已备好但尚未在
  真实构建中验证；自有服务器方案见 `docs/DEPLOY.md`

## 项目亮点

- 纯 Python 标准库实现完整 RAG 链路：解析、切分、BM25、LSA、查询改写、Prompt、大模型调用、引用溯源
- 手写 BM25 + 中文单字/bigram 分词，适配中文校园文档
- 手写 TF-IDF + 幂迭代 SVD，零依赖补齐语义召回，再用 RRF 融合两路排名
- 查询改写解决口语与正式表述的鸿沟，口语题 Recall@5 提升到 100%
- 段落感知切分策略，保证条款级检索结果的完整性
- **置信度提示与严格拒答**：融合分只反映名次，改用 BM25 绝对分（随语料规模缩放）+ 问题实义词是否在语料 + top1-top2 gap 判定三档；默认宽松只有零结果才拒答，`--strict` / API `strict` 下 NONE 直接拒答，库内 0 误拒
- **多轮追问**：追问继承上一轮话题，历史只存用户原话，避免上下文逐轮膨胀
- 零依赖 Web 界面，显示耗时、改写与置信度提示，快速连点不会串答案
- 全部单元测试通过（`campus_rag` 包 100% 分支覆盖）+ 45 道两套评测，有基线、有消融、有性能数据
- 设计取舍、失败模式和面试讲法记录在 [docs/DESIGN.md](docs/DESIGN.md)

## 关于示例数据

`data/` 下的文档是**项目演示用的示例文本，不是学校官方规定**。请替换为自己学校的正式文件，并注意文档的公开范围。
示例中的国家奖学金标准已按 2024 年起执行的政策更新为 10000 元/年；政策与标准会变化，最后核对日期 2026-12-15，使用前请以学校最新文件为准。

## License

[MIT](LICENSE)

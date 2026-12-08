# campus-rag · 校园知识库问答助手

> 把学生手册、教务文件变成能对话的知识库。检索 + 大模型回答 + 引用溯源，**零第三方依赖**。
>
> 郑州工程技术学院 · 人工智能与信息工程学院 · 大二实践项目

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-0-success)
![Tests](https://img.shields.io/badge/tests-45%20passed-success)
![Recall](https://img.shields.io/badge/Recall%405-100%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

## 项目简介

学校的规定散落在学生手册、教务通知和各种 Word 文档里，想查"奖学金要什么条件""考试作弊怎么处理"，往往要翻半天。

campus-rag 是一个**面向校园文档的 RAG（检索增强生成）问答助手**。当前 v0.4 已经完成完整链路：

- 支持 `.txt` / `.md` / `.docx`，docx 直接用标准库解压读取 XML
- 按段落和条款切分，章节标题自动跟随正文，避免把一条规定拆散
- 中文单字 + bigram 分词，手写 BM25 完成关键词召回
- 手写 LSA（TF-IDF + 幂迭代 SVD）做语义召回，RRF 融合两路排名
- 接入任意 OpenAI Chat Completions 兼容的大模型，生成带 `[1] [2]` 引用编号的回答
- 零依赖 Web 界面，检索 / AI 回答双模式
- 45 个单元测试 + 30 题检索评测，混合检索 MRR@5 达到 0.983
- **全程零第三方依赖**，clone 下来就能跑

## 效果演示

![Web 界面](docs/ui.jpg)

命令行检索：

```text
$ python main.py "奖学金申请需要什么条件" --top-k 2

问题：奖学金申请需要什么条件
检索到 2 个相关片段：

[1] 学生手册节选.txt · 片段 9 · 得分 18.29
    第四章 奖学金与助学金 第九条 学校设立国家奖学金、国家励志奖学金、校级奖学金等。 国家奖学金奖励特别优秀的全日制本专科学生，标准为每生每年8000元。

[2] 学生手册节选.txt · 片段 10 · 得分 16.74
    第十条 申请奖学金的基本条件包括：热爱祖国，遵守校纪校规，学习成绩优良，综合素质测评排名靠前。 具体评选办法以当年通知为准。
```

启用大模型后的回答模式（v0.4 实测输出，智谱 `glm-4.5-flash` 免费模型）：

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

要求：Python 3.10+，不需要 `pip install` 任何东西。

```bash
git clone https://gitee.com/shi-yuanxiang/campus-rag.git
cd campus-rag

# 单次检索（BM25）
python main.py "奖学金申请需要什么条件"

# 混合检索（BM25 + LSA），推荐
python main.py "奖学金申请需要什么条件" --hybrid

# 交互模式，输入 q 退出
python main.py --hybrid

# Web 界面（浏览器打开 http://127.0.0.1:8000）
python main.py --web --hybrid
```

把自己的资料（`.txt` / `.md` / `.docx`）放进 `data/` 即可，支持子目录。切分长度和返回条数可以调整：

```bash
python main.py "考试作弊怎么处理" --top-k 5 --chunk-size 400 --hybrid
```

### 启用 AI 回答

设置三个环境变量即可，兼容智谱、硅基流动、DeepSeek 等所有 OpenAI Chat Completions 协议的服务（模型名以服务商文档为准）。

以智谱的免费模型 `glm-4.5-flash` 为例：

```powershell
$env:CAMPUS_RAG_BASE_URL="https://open.bigmodel.cn/api/paas/v4"
$env:CAMPUS_RAG_API_KEY="你的密钥"
$env:CAMPUS_RAG_MODEL="glm-4.5-flash"

python main.py "奖学金申请需要什么条件" --answer --hybrid
python main.py --web --hybrid    # 重启后 "AI 回答" 标签会自动启用
```

> `glm-4.5-flash` 是智谱的免费模型；遇到限流可换成 `glm-4-flash-250414`。
> 硅基流动的配置示例：`https://api.siliconflow.cn/v1` + `Qwen/Qwen3-8B`。
> API Key 只放在环境变量里，不要写进代码，也不要提交到仓库。

## 项目结构

```text
campus-rag/
├── campus_rag/
│   ├── document.py    # txt / md / docx 解析（docx 用 zipfile + XML）
│   ├── chunker.py     # 段落感知切分 + 重叠窗口
│   ├── bm25.py        # 中文分词 + BM25
│   ├── semantic.py    # 零依赖 LSA：TF-IDF + 幂迭代 SVD
│   ├── hybrid.py      # BM25 + LSA 双路召回 + RRF 融合
│   ├── engine.py      # 加载 → 切分 → 建索引 → 检索
│   ├── llm.py         # OpenAI 兼容客户端（urllib 实现）
│   ├── rag.py         # 检索 → Prompt → 大模型 → 引用
│   ├── web.py         # 标准库 http.server Web 服务
│   ├── static/
│   │   └── index.html # 零依赖前端（单文件 HTML/CSS/JS）
│   ├── evaluation.py  # Recall@K / MRR 评测
│   └── cli.py         # 命令行入口
├── data/              # 示例文档（可替换成自己的资料）
├── eval/
│   ├── questions.jsonl    # 30 道评测题
│   ├── report.md          # BM25 评测报告
│   └── report_hybrid.md   # 混合检索评测报告
├── scripts/
│   └── evaluate.py    # 一键跑评测（--hybrid 可切混合检索）
├── tests/             # 45 个单元测试
├── docs/
│   └── ui.jpg         # Web 界面截图
├── main.py            # 项目入口
├── requirements.txt   # 无第三方依赖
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
        ├──────────────────┐
        ▼                  ▼
  bm25.py 关键词召回   semantic.py LSA 语义召回
        └────────┬─────────┘
                 ▼
          hybrid.py RRF 融合
                 │
 问题 ───────────┴──▶ Top-K 片段
                       │
              ┌────────┴────────┐
              ▼                 ▼
         检索模式            AI 模式
         直接返回片段       拼 Prompt → 大模型 → 带引用回答
```

Web 界面通过 `/api/search` 和 `/api/ask` 调用同一套内核；没有配置 API Key 时，AI 标签自动禁用，只保留检索。`--hybrid` 在检索和 AI 两种模式下都生效。

### 混合检索怎么做的？

BM25 靠字面词项匹配，问“挂科”不一定能召回写“不及格”的条款；纯向量检索又需要下载模型或引入依赖。v0.4 选择了一个折中方案：

1. **LSA 语义召回**：对片段做 TF-IDF，再用幂迭代求前 12 个右奇异向量，把词项映射到低维语义空间。不引入 numpy，也不下载预训练模型。
2. **RRF 融合**：BM25 和 LSA 各取一批候选，用 Reciprocal Rank Fusion 按排名融合，避免两种分数量纲不一致的问题。
3. **可退化**：语料太小、某个片段没有任何词项时，LSA 返回 0 分，RRF 自动退回 BM25 的结果，不会让检索崩掉。

评测结果：BM25 的 MRR@5 是 0.967，加入 LSA 后提升到 0.983，Top-1 从 93.3% 提升到 96.7%，Recall@5 保持 100%。代价是启动时多一次矩阵分解，示例数据（28 个片段）约 0.13 秒。

### 为什么手写 BM25，而不是直接上向量库？

1. **数据量小**：一个学校的手册和通知通常只有几百个片段，BM25 足够快、足够准。
2. **可解释**：每个结果都有明确的词项得分，方便调试"为什么没搜到"。
3. **零依赖**：不用装 numpy、chromadb、sentence-transformers，clone 即跑。
4. **先理解边界，再补语义**：v0.4 用零依赖 LSA 补上了近义、共现召回；如果以后数据量变大，可以再替换成 bge-m3 这类预训练 embedding（作为可选依赖）。

### 中文分词为什么用"单字 + bigram"？

中文没有空格。只用单字，噪声大；只用 bigram，"挂科"这类词在长句里容易切错。单字保证召回，bigram 提供语义，配合 IDF 自动压低"的、了、是"这类高频字的权重。不需要词典，也不需要下载模型。

## 检索评测

仓库里有 30 道基于示例文档的评测题，覆盖奖学金、考试、转专业、宿舍、选课、证明办理等场景。命中标准是返回片段包含答案关键词。

| 指标 | BM25 | BM25 + LSA |
|---|---|---|
| 问题数量 | 30 | 30 |
| Recall@5 | **100.0%** | **100.0%** |
| MRR@5 | 0.967 | **0.983** |
| Top-1 命中率 | 93.3% | **96.7%** |

```bash
# 纯 BM25 基线
python scripts/evaluate.py --k 5

# 混合检索，并把报告写到单独文件
python scripts/evaluate.py --k 5 --hybrid --report eval/report_hybrid.md
```

完整逐题结果见 [eval/report.md](eval/report.md) 和 [eval/report_hybrid.md](eval/report_hybrid.md)。这个评测集也是后续调优的基线：换分词、改切分、上向量检索，都先跑一遍再下结论。

## Roadmap

- [x] **v0 检索内核**：文档解析、段落切分、BM25、CLI、单元测试
- [x] **v1 大模型回答**：OpenAI 兼容客户端、Prompt 组装、引用溯源
- [x] **v2 混合检索**：零依赖 LSA + BM25 双路召回，RRF 融合
- [x] **v3 Web 界面**：零依赖前后端，检索 / AI 双模式
- [x] **v4 评测体系**：30 题评测集、Recall@K、MRR、逐题报告
- [ ] **v2.5 可选向量后端**：接入 bge-m3 等预训练 embedding（可选依赖）
- [ ] **v5 部署**：云服务器部署与访问控制（可选）

## 项目亮点

- 纯 Python 标准库实现完整 RAG 链路：解析、切分、BM25、LSA、Prompt、大模型调用、引用溯源
- 手写 BM25 + 中文单字/bigram 分词，适配中文校园文档
- 手写 TF-IDF + 幂迭代 SVD，零依赖补齐语义召回，再用 RRF 融合两路排名
- 段落感知切分策略，保证条款级检索结果的完整性
- 零依赖 Web 界面，本地一条命令即可演示
- 45 个单元测试 + 30 题评测，混合检索 Recall@5 100%、MRR 0.983、Top-1 96.7%

## 关于示例数据

`data/` 下的文档是**项目演示用的示例文本，不是学校官方规定**。请替换为自己学校的正式文件，并注意文档的公开范围。

## License

[MIT](LICENSE)

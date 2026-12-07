# campus-rag · 校园知识库问答助手

> 把学生手册、教务文件变成可检索的知识库。零第三方依赖，纯 Python 标准库实现。
>
> 郑州工程技术学院 · 人工智能与信息工程学院 · 大二实践项目

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-0-success)
![Tests](https://img.shields.io/badge/tests-8%20passed-success)
![License](https://img.shields.io/badge/license-MIT-blue)

## 项目简介

学校的规定散落在学生手册、教务通知和各种 Word 文档里，想查"奖学金要什么条件""考试作弊怎么处理"，往往要翻半天。

campus-rag 的目标是做一个**面向校园文档的 RAG（检索增强生成）问答助手**。当前 v0 完成了 RAG 的检索内核：

- 支持 `.txt` / `.md` / `.docx`，docx 直接用标准库解压读取 XML
- 按段落和条款切分，章节标题自动跟随正文，避免把一条规定拆散
- 中文单字 + bigram 分词，手写 BM25 完成相关性排序
- 命令行交互，每条结果带来源、片段编号和得分
- **零第三方依赖**，clone 下来就能跑

后续接入大模型后，就是完整的"检索 → 生成 → 引用溯源"问答链路。

## 效果演示

真实运行输出（示例数据）：

```text
$ python main.py "奖学金申请需要什么条件" --top-k 2

问题：奖学金申请需要什么条件
检索到 2 个相关片段：

[1] 学生手册节选.txt · 片段 9 · 得分 18.29
    第四章 奖学金与助学金 第九条 学校设立国家奖学金、国家励志奖学金、校级奖学金等。 国家奖学金奖励特别优秀的全日制本专科学生，标准为每生每年8000元。

[2] 学生手册节选.txt · 片段 10 · 得分 16.74
    第十条 申请奖学金的基本条件包括：热爱祖国，遵守校纪校规，学习成绩优良，综合素质测评排名靠前。 具体评选办法以当年通知为准。
```

再比如问"补考和重修有什么区别"，BM25 得分 45.33，直接把教务处 FAQ 里的对应问答排到第一：

```text
[1] 教务常见问题.txt · 片段 5 · 得分 45.33
    问：补考和重修有什么区别？答：补考是针对期末总评不及格学生安排的免费考试，只有一次机会；补考仍不及格则需要重修，重修需要重新学习和参加考试。
```

## 快速开始

要求：Python 3.10+，不需要 `pip install` 任何东西。

```bash
git clone https://github.com/<your-name>/campus-rag.git
cd campus-rag

# 单次检索
python main.py "奖学金申请需要什么条件"

# 交互模式，输入 q 退出
python main.py
```

把自己的资料（`.txt` / `.md` / `.docx`）放进 `data/` 即可，支持子目录。切分长度和返回条数可以调整：

```bash
python main.py "考试作弊怎么处理" --top-k 5 --chunk-size 400
```

## 项目结构

```text
campus-rag/
├── campus_rag/
│   ├── document.py   # txt / md / docx 解析（docx 用 zipfile + XML）
│   ├── chunker.py    # 段落感知切分 + 重叠窗口
│   ├── bm25.py       # 中文分词 + BM25
│   ├── engine.py     # 加载 → 切分 → 建索引 → 检索
│   └── cli.py        # 命令行界面
├── data/             # 示例文档（可替换成自己的资料）
├── tests/            # 8 个单元测试
├── main.py           # 项目入口
├── requirements.txt  # 无第三方依赖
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
  bm25.py 建索引（中文单字 + bigram）
        │
 问题 ──┴──▶ Top-K 片段 + 来源 + 得分
```

### 为什么手写 BM25，而不是直接上向量库？

1. **数据量小**：一个学校的手册和通知通常只有几百个片段，BM25 足够快、足够准。
2. **可解释**：每个结果都有明确的词项得分，方便调试"为什么没搜到"。
3. **零依赖**：不用装 numpy、chromadb、sentence-transformers，clone 即跑。
4. **为混合检索打基础**：v2 会加入 embedding 向量召回，和 BM25 融合。先理解关键词检索的边界，才知道向量检索补的是什么。

### 中文分词为什么用"单字 + bigram"？

中文没有空格。只用单字，噪声大；只用 bigram，"挂科"这类词在长句里容易切错。单字保证召回，bigram 提供语义，配合 IDF 自动压低"的、了、是"这类高频字的权重。不需要词典，也不需要下载模型。

## Roadmap

- [x] **v0 检索内核**：文档解析、段落切分、BM25、CLI、单元测试
- [ ] **v1 接入大模型**：检索结果拼 Prompt，生成带出处的回答
- [ ] **v2 混合检索**：bge-m3 向量召回 + BM25 融合
- [ ] **v3 Web 界面**：在浏览器里直接提问
- [ ] **v4 评测**：30 个真实问题，统计 Recall@K 和回答准确率

## 项目亮点

- 纯 Python 标准库实现 RAG 检索内核，零第三方依赖
- 手写 BM25 + 中文单字/bigram 分词，适配中文校园文档
- 段落感知切分策略，保证条款级检索结果的完整性
- 8 个单元测试覆盖文档解析、切分、排序和端到端检索

## 关于示例数据

`data/` 下的文档是**项目演示用的示例文本，不是学校官方规定**。请替换为自己学校的正式文件，并注意文档的公开范围。

## License

[MIT](LICENSE)

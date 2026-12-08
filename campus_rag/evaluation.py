"""检索评测：Recall@K、MRR 与逐题报告。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .bm25 import SearchResult
from .engine import SearchEngine


@dataclass(frozen=True)
class EvalQuestion:
    """一道评测题。"""

    question: str
    expected_source: str
    keywords: list[str]


@dataclass(frozen=True)
class EvalRow:
    """单道题的评测结果。"""

    question: str
    expected_source: str
    rank: int | None
    top_source: str | None
    top_score: float


@dataclass(frozen=True)
class EvalReport:
    """整体评测结果。"""

    k: int
    total: int
    recall: float
    mrr: float
    top1: float
    hit3: float
    ndcg: float
    rows: list[EvalRow]


def load_questions(path: str | Path) -> list[EvalQuestion]:
    """读取 JSONL 格式的评测题，并校验必填字段与重复题目。"""
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {line_number} 行不是合法 JSON") from exc
        if not isinstance(data, dict):
            raise ValueError(f"第 {line_number} 行必须是 JSON 对象")

        question = str(data.get("question", "")).strip()
        expected_source = str(data.get("expected_source", "")).strip()
        if not question:
            raise ValueError(f"第 {line_number} 行缺少 question")
        if not expected_source:
            raise ValueError(f"第 {line_number} 行缺少 expected_source")
        if question in seen:
            raise ValueError(f"第 {line_number} 行题目重复：{question}")
        seen.add(question)

        raw_keywords = data.get("keywords", [])
        if not isinstance(raw_keywords, list) or not all(
            isinstance(keyword, str) for keyword in raw_keywords
        ):
            raise ValueError(f"第 {line_number} 行 keywords 必须是字符串数组")
        keywords = [keyword.strip() for keyword in raw_keywords if keyword.strip()]
        questions.append(
            EvalQuestion(
                question=question,
                expected_source=expected_source,
                keywords=keywords,
            )
        )
    return questions


def is_relevant(result: SearchResult, question: EvalQuestion) -> bool:
    """判断片段是否包含答案。

    优先看关键词：同一份答案可能出现在不同文档里，只要片段包含答案关键词
    就算命中。没有关键词时退化为来源匹配。
    """
    if question.keywords:
        text = result.text.lower()
        return any(keyword.lower() in text for keyword in question.keywords)
    return result.source == question.expected_source


def first_relevant_rank(
    results: list[SearchResult], question: EvalQuestion
) -> int | None:
    """返回第一个相关片段的排名（从 1 开始）；没命中返回 None。"""
    for rank, result in enumerate(results, start=1):
        if is_relevant(result, question):
            return rank
    return None


def evaluate(
    engine: SearchEngine, questions: list[EvalQuestion], k: int = 5
) -> EvalReport:
    """对检索内核跑一遍评测集。

    除 Recall、MRR、Top-1 外，额外计算 Hit@3 和 nDCG@K。

    nDCG 使用二元相关性，IDCG 取**本次返回结果**中相关片段的最佳排序，
    而不是语料里全部相关片段的理论上界。因此它是同一份评测集上不同配置
    之间的相对比较指标：相关片段如果落在前 k 之外，nDCG 不会察觉，读数
    会比“按真实相关总数计算”偏乐观。需要绝对口径时应先保证 Recall@K
    接近 100%，或改用 k 大于相关片段总数的设置。
    """
    if k <= 0:
        raise ValueError("k 必须大于 0")

    rows: list[EvalRow] = []
    hits = 0
    reciprocal_sum = 0.0
    top1 = 0
    hit3 = 0
    ndcg_sum = 0.0

    for question in questions:
        results = engine.search(question.question, top_k=k)[:k]
        rank = first_relevant_rank(results, question)
        if rank is not None:
            hits += 1
            reciprocal_sum += 1 / rank
            if rank == 1:
                top1 += 1
            if rank <= 3:
                hit3 += 1

        relevances = [1 if is_relevant(result, question) else 0 for result in results]
        dcg = sum(
            relevance / math.log2(index + 2)
            for index, relevance in enumerate(relevances)
        )
        ideal = sorted(relevances, reverse=True)
        idcg = sum(
            relevance / math.log2(index + 2)
            for index, relevance in enumerate(ideal)
        )
        ndcg_sum += dcg / idcg if idcg else 0.0

        top = results[0] if results else None
        rows.append(
            EvalRow(
                question=question.question,
                expected_source=question.expected_source,
                rank=rank,
                top_source=top.source if top else None,
                top_score=top.score if top else 0.0,
            )
        )

    total = len(questions)
    denominator = total or 1
    return EvalReport(
        k=k,
        total=total,
        recall=hits / denominator,
        mrr=reciprocal_sum / denominator,
        top1=top1 / denominator,
        hit3=hit3 / denominator,
        ndcg=ndcg_sum / denominator,
        rows=rows,
    )


def report_to_dict(report: EvalReport) -> dict:
    """把报告转成稳定、适合 JSON 输出的结构。"""
    return {
        "k": report.k,
        "total": report.total,
        "metrics": {
            "recall": round(report.recall, 6),
            "mrr": round(report.mrr, 6),
            "top1": round(report.top1, 6),
            "hit3": round(report.hit3, 6),
            "ndcg": round(report.ndcg, 6),
        },
        "rows": [
            {
                "question": row.question,
                "expected_source": row.expected_source,
                "rank": row.rank,
                "top_source": row.top_source,
                "top_score": round(row.top_score, 6),
            }
            for row in report.rows
        ],
    }


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def format_markdown(
    report: EvalReport,
    title: str = "检索评测报告",
    notes: list[str] | None = None,
) -> str:
    """把评测结果渲染成 Markdown，方便直接提交到仓库。"""
    lines = [f"# {title}", ""]
    if notes:
        lines.extend(f"- {note}" for note in notes)
        lines.append("")
    lines.extend(
        [
            f"- 问题数量：{report.total}",
            f"- Recall@{report.k}：{report.recall:.1%}",
            f"- MRR@{report.k}：{report.mrr:.3f}",
            f"- Top-1 命中率：{report.top1:.1%}",
            f"- Hit@3：{report.hit3:.1%}",
            f"- nDCG@{report.k}：{report.ndcg:.3f}",
            "",
            "命中标准：返回片段包含该题答案关键词（不限制来源文档）。",
            "",
            "| # | 问题 | 期望来源 | 首次命中排名 | 实际 Top-1 来源 | 得分 |",
            "|---|---|---|---|---|---|",
        ]
    )
    for index, row in enumerate(report.rows, start=1):
        rank = str(row.rank) if row.rank else "未命中"
        top_source = row.top_source or "—"
        lines.append(
            f"| {index} | {_escape_cell(row.question)} | "
            f"{_escape_cell(row.expected_source)} | {rank} | "
            f"{_escape_cell(top_source)} | {row.top_score:.2f} |"
        )
    return "\n".join(lines) + "\n"

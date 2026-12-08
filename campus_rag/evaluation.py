"""检索评测：Recall@K、MRR 与逐题报告。"""

from __future__ import annotations

import json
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
    rows: list[EvalRow]


def load_questions(path: str | Path) -> list[EvalQuestion]:
    """读取 JSONL 格式的评测题。"""
    questions: list[EvalQuestion] = []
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
        questions.append(
            EvalQuestion(
                question=data["question"],
                expected_source=data["expected_source"],
                keywords=list(data.get("keywords", [])),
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
    """对检索内核跑一遍评测集。"""
    rows: list[EvalRow] = []
    hits = 0
    reciprocal_sum = 0.0
    top1 = 0

    for question in questions:
        results = engine.search(question.question, top_k=k)
        rank = first_relevant_rank(results, question)
        if rank is not None:
            hits += 1
            reciprocal_sum += 1 / rank
            if rank == 1:
                top1 += 1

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
        rows=rows,
    )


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

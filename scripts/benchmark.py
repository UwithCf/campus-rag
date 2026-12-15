#!/usr/bin/env python3
"""检索性能基准：索引构建耗时 + 单次查询延迟。

不需要第三方依赖，直接运行：

    python scripts/benchmark.py
    python scripts/benchmark.py --repeats 200 --report eval/benchmark.md
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from campus_rag import __version__
from campus_rag.engine import SearchEngine
from campus_rag.evaluation import load_questions
from campus_rag.hybrid import HybridSearchEngine
from campus_rag.query import ExpandedSearchEngine


def percentile(values: list[float], ratio: float) -> float:
    """线性插值百分位，避免依赖 statistics.quantiles 的边界差异。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * ratio
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def measure(call, questions: list[str], repeats: int, warmup: int) -> list[float]:
    """按题目循环调用，返回每次查询的毫秒数。"""
    for index in range(warmup):
        call(questions[index % len(questions)])
    samples: list[float] = []
    for index in range(repeats):
        question = questions[index % len(questions)]
        started = time.perf_counter()
        call(question)
        samples.append((time.perf_counter() - started) * 1000)
    return samples


def format_ms(value: float) -> str:
    return f"{value:.2f} ms"


def main() -> int:
    # 同 evaluate.py：Windows 控制台默认 GBK，脚本入口也要显式转 UTF-8，
    # 否则被管道捕获时中文全是乱码。
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="campus-rag 检索性能基准")
    parser.add_argument("--data", default=str(ROOT / "data"), help="文档目录")
    parser.add_argument(
        "--questions",
        default=str(ROOT / "eval" / "questions.jsonl"),
        help="查询集合（循环使用）",
    )
    parser.add_argument("--repeats", type=int, default=100, help="每种检索器的查询次数")
    parser.add_argument("--warmup", type=int, default=5, help="预热次数")
    parser.add_argument(
        "--report",
        default=None,
        help="报告输出路径（默认只打印不落盘；存档可传 eval/benchmark.md）",
    )
    args = parser.parse_args()

    questions = [item.question for item in load_questions(args.questions)]
    if not questions:
        print("查询集合为空。", file=sys.stderr)
        return 1
    repeats = max(1, args.repeats)
    warmup = max(0, args.warmup)

    started = time.perf_counter()
    base = SearchEngine(args.data)
    bm25_build_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    hybrid = HybridSearchEngine(base)
    hybrid_build_ms = (time.perf_counter() - started) * 1000
    lsa_build_ms = max(0.0, hybrid_build_ms - bm25_build_ms)

    expanded = ExpandedSearchEngine(hybrid)
    engines = [
        ("BM25", lambda query: base.search(query, top_k=5)),
        ("LSA（仅语义）", lambda query: hybrid.lsa.search(query, top_k=5)),
        ("BM25 + LSA（RRF）", lambda query: hybrid.search(query, top_k=5)),
        ("BM25 + LSA + 查询改写", lambda query: expanded.search(query, top_k=5)),
    ]

    results = [(label, measure(call, questions, repeats, warmup)) for label, call in engines]

    lines = [
        "# 检索性能基准",
        "",
        f"- 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- 版本：campus-rag {__version__}",
        f"- 命令：{' '.join(sys.argv)}",
        (
            f"- 机器：{platform.platform()} / Python {platform.python_version()} / "
            f"{platform.machine()} / {platform.processor() or 'CPU'}"
        ),
        f"- 知识库：{len(base.documents)} 篇文档 / {len(base.chunks)} 个片段",
        f"- 查询：{repeats} 次（循环使用 {len(questions)} 道评测题，预热 {warmup} 次）",
        "",
        "## 索引构建",
        "",
        "| 阶段 | 耗时 |",
        "|---|---|",
        f"| BM25（解析 + 切分 + 建索引） | {format_ms(bm25_build_ms)} |",
        f"| LSA（TF-IDF + 幂迭代 SVD） | {format_ms(lsa_build_ms)} |",
        f"| 混合检索总计 | {format_ms(hybrid_build_ms)} |",
        "",
        "## 单次查询延迟",
        "",
        "| 检索器 | 平均 | P50 | P95 | 约 QPS |",
        "|---|---|---|---|---|",
    ]
    for label, samples in results:
        mean = sum(samples) / len(samples)
        lines.append(
            f"| {label} | {format_ms(mean)} | "
            f"{format_ms(percentile(samples, 0.5))} | "
            f"{format_ms(percentile(samples, 0.95))} | "
            f"{1000 / mean:.0f} |"
        )

    lines.extend(
        [
            "",
            (
                "> 延迟包含完整查询路径（分词、打分、排序）；LSA 一列只测语义分支，"
                "用于观察混合检索两路的开销。数据规模只有几十个片段，"
                "绝对值受机器和预热影响，适合做同一台机器上的横向对比。"
            ),
            "",
        ]
    )

    print("\n".join(lines))
    if args.report:
        Path(args.report).write_text("\n".join(lines), encoding="utf-8")
        print(f"报告已写入：{args.report}")
    else:
        print("报告未落盘（加 --report 路径可存档）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

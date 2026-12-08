#!/usr/bin/env python3
"""运行检索评测，生成 eval/report*.md。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from campus_rag.engine import SearchEngine
from campus_rag.evaluation import evaluate, format_markdown, load_questions
from campus_rag.hybrid import HybridSearchEngine
from campus_rag.query import ExpandedSearchEngine, describe_mode


def main() -> int:
    parser = argparse.ArgumentParser(description="campus-rag 检索评测")
    parser.add_argument("--data", default=str(ROOT / "data"), help="文档目录")
    parser.add_argument(
        "--questions",
        default=str(ROOT / "eval" / "questions.jsonl"),
        help="评测题文件",
    )
    parser.add_argument("--k", type=int, default=5, help="Recall@K 的 K")
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="评测 BM25 + LSA 混合检索（默认仅 BM25）",
    )
    parser.add_argument(
        "--expand",
        action="store_true",
        help="启用查询改写（口语同义词扩展）",
    )
    parser.add_argument(
        "--report", default=str(ROOT / "eval" / "report.md"), help="报告输出路径"
    )
    args = parser.parse_args()

    base_engine = SearchEngine(args.data)
    engine = HybridSearchEngine(base_engine) if args.hybrid else base_engine
    if args.expand:
        engine = ExpandedSearchEngine(engine)
    questions = load_questions(args.questions)
    if not questions:
        print("评测题为空。", file=sys.stderr)
        return 1

    report = evaluate(engine, questions, k=args.k)
    mode_label, _ = describe_mode(getattr(engine, "mode", "bm25"))
    notes = [
        f"检索模式：{mode_label}",
        f"知识库：{len(engine.documents)} 篇文档 / {len(engine.chunks)} 个片段",
        f"评测集：{Path(args.questions).name}",
    ]
    Path(args.report).write_text(
        format_markdown(
            report,
            title=f"检索评测报告 · {mode_label}",
            notes=notes,
        ),
        encoding="utf-8",
    )

    print(f"检索模式：{mode_label}")
    print(f"知识库：{len(engine.documents)} 篇文档 / {len(engine.chunks)} 个片段")
    print(f"问题数量：{report.total}")
    print(f"Recall@{report.k}：{report.recall:.1%}")
    print(f"MRR@{report.k}：{report.mrr:.3f}")
    print(f"Top-1 命中率：{report.top1:.1%}")
    print(f"报告已写入：{args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

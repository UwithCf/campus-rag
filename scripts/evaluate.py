#!/usr/bin/env python3
"""运行检索评测，生成 eval/report*.md。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from campus_rag import __version__
from campus_rag.engine import SearchEngine
from campus_rag.evaluation import (
    evaluate,
    format_markdown,
    load_questions,
    report_to_dict,
)
from campus_rag.hybrid import HybridSearchEngine
from campus_rag.query import ExpandedSearchEngine, describe_mode


def main() -> int:
    # Windows 控制台默认用 GBK，直接 print 中文会抛 UnicodeEncodeError
    # （或在被管道捕获时吐乱码）。CLI 入口已经这样处理，脚本入口也要一致，
    # 否则同一条命令 `python scripts/evaluate.py` 在 Linux 正常、在 Windows 乱码。
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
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
        "--report",
        default=None,
        help="报告输出路径（默认不写文件，只打印指标）",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 输出指标和逐题结果（便于 CI / 自动化）",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=None,
        help="Recall@K 下限，低于该值返回非 0（0~1）",
    )
    parser.add_argument(
        "--min-mrr",
        type=float,
        default=None,
        help="MRR@K 下限，低于该值返回非 0（0~1）",
    )
    parser.add_argument(
        "--min-ndcg",
        type=float,
        default=None,
        help="nDCG@K 下限，低于该值返回非 0（0~1）",
    )
    args = parser.parse_args()
    if args.k <= 0:
        print("--k 必须大于 0", file=sys.stderr)
        return 2
    for name in ("min_recall", "min_mrr", "min_ndcg"):
        value = getattr(args, name)
        if value is not None and not 0 <= value <= 1:
            print(f"--{name.replace('_', '-')} 必须在 0~1 之间", file=sys.stderr)
            return 2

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
        f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"版本：campus-rag {__version__}",
        f"命令：{' '.join(sys.argv)}",
        f"检索模式：{mode_label}",
        f"知识库：{len(engine.documents)} 篇文档 / {len(engine.chunks)} 个片段",
        f"评测集：{Path(args.questions).name}",
    ]
    # 只有显式传 --report 才写文件。
    #
    # 以前 --report 默认就是 eval/report.md，于是任何一次裸跑
    # `python scripts/evaluate.py` 都会把仓库存档的 BM25 基线报告悄悄覆盖掉
    # —— 换个 --hybrid 再跑一次，eval/report.md 就变成混合检索的结果，
    # 而 README 里还写着「report.md 是 BM25 报告」，存档和文档对不上，
    # 且 git diff 里只显示「数字变了」，看不出是被别的模式覆盖的。
    # 现在的规则：默认不落盘，要存档就自己写清楚路径。
    if args.report:
        target = Path(args.report)
        target.write_text(
            format_markdown(
                report,
                title=f"检索评测报告 · {mode_label}",
                notes=notes,
            ),
            encoding="utf-8",
        )

    if args.json:
        payload = {
            "mode": mode_label,
            "documents": len(engine.documents),
            "chunks": len(engine.chunks),
            "questions": Path(args.questions).name,
            **report_to_dict(report),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"检索模式：{mode_label}")
        print(f"知识库：{len(engine.documents)} 篇文档 / {len(engine.chunks)} 个片段")
        print(f"问题数量：{report.total}")
        print(f"Recall@{report.k}：{report.recall:.1%}")
        print(f"MRR@{report.k}：{report.mrr:.3f}")
        print(f"Top-1 命中率：{report.top1:.1%}")
        print(f"Hit@3：{report.hit3:.1%}")
        print(f"nDCG@{report.k}：{report.ndcg:.3f}")
        if args.report:
            print(f"报告已写入：{args.report}")
        else:
            print("报告未落盘（加 --report 路径可存档）")

    failures: list[str] = []
    thresholds = (
        ("Recall", report.recall, args.min_recall),
        ("MRR", report.mrr, args.min_mrr),
        ("nDCG", report.ndcg, args.min_ndcg),
    )
    for label, value, threshold in thresholds:
        if threshold is not None and value + 1e-9 < threshold:
            failures.append(f"{label} {value:.3f} < 下限 {threshold:.3f}")
    if failures:
        for failure in failures:
            print(f"未达标：{failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

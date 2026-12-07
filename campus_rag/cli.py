"""命令行界面：一次检索或交互式检索。"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .engine import SearchEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="campus-rag",
        description="校园知识库问答助手 v0：BM25 检索内核（零第三方依赖）",
    )
    parser.add_argument("question", nargs="*", help="要检索的问题；留空则进入交互模式")
    parser.add_argument("--data", default="data", help="文档目录（默认 data/）")
    parser.add_argument("--top-k", type=int, default=3, help="返回片段数量（默认 3）")
    parser.add_argument("--chunk-size", type=int, default=300, help="单个片段长度上限（默认 300）")
    return parser


def print_results(engine: SearchEngine, question: str, top_k: int) -> None:
    results = engine.search(question, top_k=top_k)
    print(f"\n问题：{question}")
    if not results:
        print("没有检索到相关内容，换一种说法试试。")
        return

    print(f"检索到 {len(results)} 个相关片段：\n")
    for rank, result in enumerate(results, start=1):
        preview = " ".join(result.text.split())
        print(f"[{rank}] {result.source} · 片段 {result.index} · 得分 {result.score:.2f}")
        print(f"    {preview}\n")


def interactive(engine: SearchEngine, top_k: int) -> None:
    print(f"校园知识库检索助手 v{__version__}（输入 q 退出）")
    print(f"已加载 {len(engine.documents)} 篇文档，切分为 {len(engine.chunks)} 个片段\n")
    while True:
        try:
            question = input("问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return
        if question.lower() in {"q", "quit", "exit"}:
            print("再见。")
            return
        if question:
            print_results(engine, question, top_k)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)

    try:
        engine = SearchEngine(args.data, chunk_size=args.chunk_size)
    except (FileNotFoundError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    question = " ".join(args.question).strip()
    if question:
        print_results(engine, question, args.top_k)
    else:
        interactive(engine, args.top_k)
    return 0

"""命令行界面：检索、RAG 回答或启动 Web 服务。"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from . import __version__
from .confidence import Confidence, assess
from .document import PDFUnavailableError, skipped_documents
from .engine import SearchEngine
from .hybrid import HybridSearchEngine
from .llm import LLMClient, LLMConfig, LLMError
from .query import ConversationalSearchEngine, ExpandedSearchEngine, describe_mode
from .rag import NO_ANSWER_HINT, RAGPipeline

ENV_HELP = """未配置大模型 API。请先设置以下环境变量（Windows PowerShell 示例）：

  $env:CAMPUS_RAG_BASE_URL="https://open.bigmodel.cn/api/paas/v4"
  $env:CAMPUS_RAG_API_KEY="你的密钥"
  $env:CAMPUS_RAG_MODEL="glm-4.7-flash"

glm-4.7-flash 是智谱的免费模型（2026-12 核对，模型名与免费额度以官方模型页为准）。
兼容 OpenAI Chat Completions 协议的服务都可以使用（智谱、硅基流动、DeepSeek 等）。
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="campus-rag",
        description="校园知识库问答助手：BM25 / 混合检索 + RAG 问答（零第三方依赖）",
    )
    parser.add_argument("question", nargs="*", help="要检索的问题；留空则进入交互模式")
    parser.add_argument("--data", default="data", help="文档目录（默认 data/）")
    parser.add_argument("--top-k", type=int, default=3, help="返回片段数量（默认 3）")
    parser.add_argument("--chunk-size", type=int, default=300, help="单个片段长度上限（默认 300）")
    parser.add_argument("--answer", action="store_true", help="调用大模型生成带引用的回答")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="严格模式（仅 --answer 生效）：库外问题直接拒答，不调用大模型",
    )
    parser.add_argument("--hybrid", action="store_true", help="启用 BM25 + LSA 混合检索")
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="把 LSA 索引缓存到该目录，重启后直接复用（仅 --hybrid 生效）",
    )
    parser.add_argument(
        "--no-expand",
        action="store_true",
        help="关闭查询改写（默认会把“挂科”等口语补成“不及格”等正式表述）",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 输出检索或回答结果，便于脚本调用",
    )
    parser.add_argument("--web", action="store_true", help="启动 Web 界面")
    parser.add_argument(
        "--host",
        default=None,
        help="Web 监听地址（默认 127.0.0.1；云平台设置 PORT 时自动用 0.0.0.0）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Web 端口（默认 8000，或读 PORT 环境变量）",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def expanded_query(engine: SearchEngine, question: str) -> str | None:
    """返回实际用于检索的改写结果；没有改写时返回 None。"""
    expand = getattr(engine, "expand", None)
    if not callable(expand):
        return None
    prefix = question.strip()
    expanded = expand(prefix)
    return expanded if expanded != prefix else None


def expansion_terms(engine: SearchEngine, question: str) -> list[str]:
    """返回实际追加的同义词，用于在命令行展示改写结果。"""
    expanded = expanded_query(engine, question)
    if not expanded:
        return []
    prefix = question.strip()
    return expanded[len(prefix) :].split()


def print_results(
    engine: SearchEngine, question: str, top_k: int, json_output: bool = False
) -> None:
    terms = expansion_terms(engine, question)
    results = engine.search(question, top_k=top_k)
    mode_label, score_label = describe_mode(getattr(engine, "mode", "bm25"))
    # 置信度必须基于本轮实际检索使用的查询；追问补全后再评估才不会被误拒。
    actual = getattr(engine, "last_query", None) or question
    report = _assess(engine, actual, top_k)
    resolved = getattr(engine, "last_resolved", None)
    if json_output:
        payload = {
            "question": question,
            "mode": getattr(engine, "mode", "bm25"),
            "results": [asdict(result) for result in results],
        }
        expanded = expanded_query(engine, question)
        if expanded:
            payload["expanded_query"] = expanded
        if resolved:
            payload["resolved_query"] = resolved
        if report is not None:
            payload["confidence"] = report.level.value
            payload["confidence_label"] = report.level.label
            if report.reason:
                payload["confidence_reason"] = report.reason
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"\n问题：{question}")
    if resolved:
        print(f"结合上文：{resolved}")
    if terms:
        print(f"查询改写：{' '.join(terms)}")
    if not results:
        print(f"没有检索到相关内容（{mode_label}），换一种说法试试。")
        return

    if report is not None and report.level is not Confidence.HIGH:
        print(f"提示：{report.level.label}，结果可能不准确。")

    print(f"检索到 {len(results)} 个相关片段（{mode_label}）：\n")
    for rank, result in enumerate(results, start=1):
        preview = " ".join(result.text.split())
        print(f"[{rank}] {result.source} · 片段 {result.index} · {score_label} {result.score:.2f}")
        print(f"    {preview}\n")


def _assess(engine: SearchEngine, question: str, top_k: int):
    """给检索结果附置信度；引擎不支持时返回 None。"""
    scorer = getattr(engine, "bm25_scores", None)
    index = getattr(engine, "bm25", None)
    if not callable(scorer) or index is None:
        return None
    try:
        return assess(question, index, scorer(question, top_k=top_k))
    except (AttributeError, TypeError, ValueError):
        return None


def print_answer(
    pipeline: RAGPipeline,
    question: str,
    top_k: int,
    json_output: bool = False,
    strict: bool = False,
) -> int:
    terms = expansion_terms(pipeline.engine, question)
    if not json_output:
        print(f"\n问题：{question}")
        if terms:
            print(f"查询改写：{' '.join(terms)}")
        print()
    try:
        if strict:
            result = pipeline.answer(question, top_k=top_k, strict=True)
        else:
            result = pipeline.answer(question, top_k=top_k)
    except LLMError as exc:
        if json_output:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"错误：{exc}", file=sys.stderr)
        return 1

    if json_output:
        payload = {
            "question": question,
            "mode": getattr(pipeline.engine, "mode", "bm25"),
            "answer": result.answer,
            "sources": [asdict(source) for source in result.sources],
            "citations": list(result.citations),
            "invalid_citations": list(result.invalid_citations),
            "confidence": result.confidence.value,
            "refused": result.refused,
        }
        expanded = expanded_query(pipeline.engine, question)
        if expanded:
            payload["expanded_query"] = expanded
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    _, score_label = describe_mode(getattr(pipeline.engine, "mode", "bm25"))
    print(f"回答：\n{result.answer}")
    if result.refused:
        print(f"\n{NO_ANSWER_HINT}", file=sys.stderr)
    elif result.confidence is Confidence.LOW:
        print(
            "\n注意：检索到的资料与问题相关度偏低，回答仅供参考。",
            file=sys.stderr,
        )
    if result.invalid_citations:
        print(
            "注意：回答引用了不存在的来源 "
            + " ".join(f"[{index}]" for index in result.invalid_citations),
            file=sys.stderr,
        )
    if result.sources:
        print("\n依据：")
        for rank, source in enumerate(result.sources, start=1):
            preview = " ".join(source.text.split())
            print(
                f"[{rank}] {source.source} · 片段 {source.index} · {score_label} {source.score:.2f}"
            )
            print(f"    {preview}")
    print()
    return 0


def _warn_skipped() -> None:
    """提示加载时被跳过的文件——静默吞掉会让用户以为文档已生效。"""
    skipped = skipped_documents()
    if not skipped:
        return
    print(f"注意：{len(skipped)} 个文件无法解析，已跳过：", file=sys.stderr)
    for item in skipped[:5]:
        print(f"  - {item}", file=sys.stderr)


def interactive(engine: SearchEngine, top_k: int) -> None:
    mode_label, _ = describe_mode(getattr(engine, "mode", "bm25"))
    print(f"校园知识库检索助手 v{__version__}（{mode_label}）")
    print(f"已加载 {len(engine.documents)} 篇文档，切分为 {len(engine.chunks)} 个片段")
    _warn_skipped()
    if isinstance(engine, ConversationalSearchEngine):
        print("支持追问（“那一周以上呢”），输入 new 开始新话题，q 退出\n")
    else:
        print("输入 q 退出\n")
    while True:
        try:
            question = input("问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return
        if question.lower() in {"q", "quit", "exit"}:
            print("再见。")
            return
        if question.lower() in {"new", "reset", "新话题"}:
            if isinstance(engine, ConversationalSearchEngine):
                engine.reset()
                print("已开始新话题。\n")
            continue
        if question:
            print_results(engine, question, top_k)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)

    try:
        base_engine = SearchEngine(args.data, chunk_size=args.chunk_size)
    except PDFUnavailableError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    engine = (
        HybridSearchEngine(base_engine, cache_dir=args.cache_dir) if args.hybrid else base_engine
    )
    if not args.no_expand:
        engine = ExpandedSearchEngine(engine)
    # 最外层加多轮上下文：追问能继承上一轮话题
    engine = ConversationalSearchEngine(engine)

    config = LLMConfig.from_env()
    pipeline = RAGPipeline(engine, LLMClient(config)) if config else None

    if args.web:
        from .web import serve

        serve(engine, host=args.host, port=args.port, pipeline=pipeline)
        return 0

    question = " ".join(args.question).strip()

    if args.answer:
        if pipeline is None:
            if args.json:
                print(
                    json.dumps(
                        {"error": "未配置大模型 API，无法生成回答"},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                print(ENV_HELP, file=sys.stderr)
            return 2
        if not question:
            print("错误：--answer 需要提供问题。", file=sys.stderr)
            return 2
        return print_answer(
            pipeline, question, args.top_k, json_output=args.json, strict=args.strict
        )

    if args.json and not question:
        print(
            json.dumps(
                {"error": "JSON 模式需要提供问题，不支持交互模式"},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 2

    if question:
        print_results(engine, question, args.top_k, json_output=args.json)
    else:
        interactive(engine, args.top_k)
    return 0


if __name__ == "__main__":  # 支持 python -m campus_rag.cli
    raise SystemExit(main())

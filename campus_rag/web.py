"""零依赖 Web 界面：基于标准库 http.server。"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import __version__
from .confidence import ConfidenceReport, assess
from .document import pdf_available, skipped_documents
from .engine import SearchEngine
from .llm import LLMError
from .query import describe_mode, stateless_engine
from .rag import ConversationalRAG, RAGPipeline, _accepts_history

STATIC_DIR = Path(__file__).parent / "static"
INDEX_FILE = STATIC_DIR / "index.html"
MAX_BODY_BYTES = 64_000
MAX_QUESTION_CHARS = 500

# 会话 id 由客户端通过这个请求头带上；不带则视为匿名单轮请求
SESSION_HEADER = "X-Session-Id"
# 最多同时保留多少条会话，超出时淘汰最久未使用的
MAX_SESSIONS = 64
# URL 查询参数 / JSON 字段里代表"开启"的 strict 取值
_STRICT_TRUE = frozenset({"1", "true", "yes", "on"})


class SessionStore:
    """按 session id 保存多轮对话，供 ThreadingHTTPServer 并发使用。

    服务器是多线程的，会话字典必须加锁；同时限制会话数量，避免长时间
    运行后内存无限增长。

    只要求 pipeline 提供 ``answer(question, top_k=..., history=...)``；
    不接受 history 参数的最小实现也能用，只是退化为单轮。
    """

    def __init__(self, pipeline: RAGPipeline, max_sessions: int = MAX_SESSIONS):
        self._pipeline = pipeline
        self._max_sessions = max(1, max_sessions)
        self._lock = threading.Lock()
        self._conversations: dict[str, ConversationalRAG] = {}
        self._order: list[str] = []
        self._supports_history = _accepts_history(pipeline)

    def _new_conversation(self, max_turns: int) -> ConversationalRAG:
        # 每个会话派生独立的 pipeline / engine：ConversationalSearchEngine
        # 的 previous_question 存在实例上，多线程共享会让 A 的追问拿到
        # B 的上文。pipeline 没有 fork（测试替身）时退回共享实例。
        fork_pipeline = getattr(self._pipeline, "fork", None)
        pipeline = fork_pipeline() if callable(fork_pipeline) else self._pipeline
        return ConversationalRAG(pipeline, max_turns=max_turns)

    def _evict_locked(self) -> None:
        """超出上限时淘汰最久未使用的会话，但跳过正在处理请求的会话。"""
        while len(self._order) > self._max_sessions:
            victim = next(
                (key for key in self._order[:-1] if not self._conversations[key].busy),
                None,
            )
            if victim is None:
                break
            self._order.remove(victim)
            self._conversations.pop(victim, None)

    def get(self, session_id: str | None) -> ConversationalRAG:
        key = (session_id or "").strip()
        if not key:
            # 不带会话头的请求必须彼此隔离：不缓存、不记历史，每次都是
            # 独立的一次性会话，避免所有匿名客户端共享多轮上下文。
            return self._new_conversation(0)
        with self._lock:
            existing = self._conversations.get(key)
            if existing is not None:
                self._order.remove(key)
                self._order.append(key)
                return existing

            conversation = self._new_conversation(
                # 不支持 history 的实现不必记录历史，避免白占内存
                3 if self._supports_history else 0,
            )
            self._conversations[key] = conversation
            self._order.append(key)
            self._evict_locked()
            return conversation

    def reset(self, session_id: str | None) -> None:
        key = (session_id or "").strip()
        if not key:
            return
        with self._lock:
            conversation = self._conversations.pop(key, None)
            if key in self._order:
                self._order.remove(key)
        if conversation is not None:
            conversation.reset()

    def __len__(self) -> int:
        with self._lock:
            return len(self._conversations)


def _json_bytes(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _assess_query(engine: SearchEngine, query: str, top_k: int) -> ConfidenceReport | None:
    """给检索结果附一个置信度判断；引擎不支持时返回 None。"""
    scorer = getattr(engine, "bm25_scores", None)
    index = getattr(engine, "bm25", None)
    if not callable(scorer) or index is None:
        return None
    try:
        return assess(query, index, scorer(query, top_k=top_k))
    except (AttributeError, TypeError, ValueError):
        # 置信度只是加分项，失败不应该让检索整体报错
        return None


def make_handler(engine: SearchEngine, pipeline: RAGPipeline | None):
    """为每个服务器实例绑定检索内核，避免全局状态。"""

    # /api/search 是独立检索，不能碰会话上下文：拆掉外层会话包装，
    # 保留查询改写等只读语义。
    search_engine = stateless_engine(engine)
    sessions = SessionStore(pipeline) if pipeline is not None else None

    class CampusRAGHandler(BaseHTTPRequestHandler):
        server_version = f"campus-rag/{__version__}"

        def version_string(self) -> str:
            """不要通过 Server 头泄露 Python 解释器版本。"""
            return self.server_version

        def _common_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Permissions-Policy",
                "camera=(), microphone=(), geolocation=()",
            )
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; "
                "base-uri 'none'; "
                "object-src 'none'; "
                "frame-ancestors 'none'; "
                "form-action 'self'; "
                "img-src 'self' data:; "
                "style-src 'self' 'unsafe-inline'; "
                "script-src 'self' 'unsafe-inline'; "
                "connect-src 'self'",
            )

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = _json_bytes(payload)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._common_headers()
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self) -> None:
            if not INDEX_FILE.exists():
                self._send_json({"error": "Web 页面文件缺失"}, status=500)
                return
            body = INDEX_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self._common_headers()
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send_html()
                return

            if parsed.path == "/api/health":
                self._send_json(
                    {
                        "status": "ok",
                        "version": __version__,
                        "documents": len(search_engine.documents),
                        "chunks": len(search_engine.chunks),
                        "llm": pipeline is not None,
                        "mode": getattr(search_engine, "mode", "bm25"),
                        "max_question_chars": MAX_QUESTION_CHARS,
                        "multi_turn": True,
                        "confidence": True,
                        "pdf": pdf_available(),
                        "skipped": skipped_documents(),
                    }
                )
                return

            if parsed.path == "/api/search":
                params = parse_qs(parsed.query)
                query = (params.get("q") or [""])[0].strip()
                if not query:
                    self._send_json({"error": "缺少查询参数 q"}, status=400)
                    return
                if len(query) > MAX_QUESTION_CHARS:
                    self._send_json(
                        {"error": f"问题过长（最多 {MAX_QUESTION_CHARS} 字）"},
                        status=400,
                    )
                    return
                try:
                    top_k = int((params.get("k") or ["3"])[0])
                except ValueError:
                    top_k = 3
                top_k = max(1, min(top_k, 10))

                started = time.perf_counter()
                results = search_engine.search(query, top_k=top_k)
                elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

                payload = {
                    "query": query,
                    "results": [asdict(result) for result in results],
                    "elapsed_ms": elapsed_ms,
                }
                # 让前端能提示"资料可能不足"，避免用户误信擦边结果
                report = _assess_query(search_engine, query, top_k)
                if report is not None:
                    payload["confidence"] = report.level.value
                    payload["confidence_label"] = report.level.label
                    if report.reason:
                        payload["confidence_reason"] = report.reason
                expand = getattr(search_engine, "expand", None)
                if callable(expand):
                    expanded = expand(query)
                    if expanded != query:
                        payload["expanded_query"] = expanded
                self._send_json(payload)
                return

            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/reset":
                # 只清会话状态，不需要大模型，因此在 pipeline 检查之前处理
                if sessions is not None:
                    sessions.reset(self.headers.get(SESSION_HEADER))
                self._send_json({"status": "ok"})
                return

            if path != "/api/ask":
                self._send_json({"error": "not found"}, status=404)
                return

            if pipeline is None:
                self._send_json(
                    {"error": "未配置大模型 API，当前仅支持检索模式"},
                    status=503,
                )
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json({"error": "请求体无效"}, status=400)
                return

            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                question = str(payload.get("question", "")).strip()
            except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
                self._send_json({"error": "JSON 解析失败"}, status=400)
                return

            if not question:
                self._send_json({"error": "问题不能为空"}, status=400)
                return
            if len(question) > MAX_QUESTION_CHARS:
                self._send_json(
                    {"error": f"问题过长（最多 {MAX_QUESTION_CHARS} 字）"},
                    status=400,
                )
                return

            # strict 同时支持 JSON 字段与查询参数；WSGI 入口会把 query 拼到 path
            query_strict = parse_qs(urlparse(self.path).query).get("strict", [""])[0]
            strict = (
                str(payload.get("strict", "")).lower() in _STRICT_TRUE
                or str(query_strict).lower() in _STRICT_TRUE
            )

            started = time.perf_counter()
            try:
                conversation = sessions.get(self.headers.get(SESSION_HEADER))
                answer = conversation.ask(question, strict=strict)
            except LLMError as exc:
                self._send_json({"error": str(exc)}, status=502)
                return
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

            payload = {
                "question": question,
                "answer": answer.answer,
                "sources": [asdict(source) for source in answer.sources],
                "citations": list(answer.citations),
                "invalid_citations": list(answer.invalid_citations),
                "confidence": answer.confidence.value,
                "refused": answer.refused,
                "elapsed_ms": elapsed_ms,
                "turns": len(conversation.history),
            }
            # 从本会话的 pipeline 读取上下文，不能读共享 pipeline 的引擎状态
            ask_engine = getattr(conversation.pipeline, "engine", None)
            expand = getattr(ask_engine, "expand", None)
            if callable(expand):
                expanded = expand(question)
                if expanded != question:
                    payload["expanded_query"] = expanded
            resolved = getattr(ask_engine, "last_resolved", None)
            if resolved:
                payload["resolved_query"] = resolved
            self._send_json(payload)

        def log_message(self, format: str, *args) -> None:
            print(f"[web] {self.address_string()} {format % args}")

    return CampusRAGHandler


def cloud_host_port(host: str | None = None, port: int | None = None) -> tuple[str, int]:
    """解析监听地址，兼容免费云平台（Render / Railway / Koyeb 等）。

    这些平台会注入 ``PORT`` 环境变量，并要求服务监听 ``0.0.0.0`` 才能从
    外部访问。显式传入的 host/port 优先级最高，其次是环境变量。
    """
    env_host = os.environ.get("HOST", "").strip()
    env_port = os.environ.get("PORT", "").strip()

    resolved_host = host or env_host or "127.0.0.1"
    if port is not None:
        resolved_port = port
    elif env_port:
        try:
            resolved_port = int(env_port)
        except ValueError as exc:
            raise ValueError(f"PORT 环境变量不是合法端口：{env_port}") from exc
    else:
        resolved_port = 8000

    # 平台部署时通常不传 host，但只要设置了 PORT 就说明在容器里，
    # 此时必须监听全网卡，否则健康检查探不到。
    if host is None and env_port and not env_host:
        resolved_host = "0.0.0.0"
    return resolved_host, resolved_port


def serve(
    engine: SearchEngine,
    host: str | None = None,
    port: int | None = None,
    pipeline: RAGPipeline | None = None,
) -> None:
    """启动 Web 服务，阻塞直到收到中断信号。

    既可以在本机跑（默认 127.0.0.1:8000），也可以直接部署到免费云平台：
    平台注入 ``PORT`` 时自动监听 ``0.0.0.0``。
    """
    host, port = cloud_host_port(host, port)
    server = ThreadingHTTPServer((host, port), make_handler(engine, pipeline))
    # 云平台用 SIGTERM 优雅停机；把 close 交给 finally 统一处理
    stop = threading.Event()

    def _on_signal(signum, frame):
        stop.set()

    for signal_name in ("SIGTERM", "SIGINT"):
        signal_value = getattr(signal, signal_name, None)
        if signal_value is not None:
            # 非主线程或平台不支持时忽略，退回 KeyboardInterrupt
            with contextlib.suppress(ValueError, OSError):
                signal.signal(signal_value, _on_signal)

    print(f"校园知识库 Web 界面：http://{host}:{port}")
    print(f"已加载 {len(engine.documents)} 篇文档 / {len(engine.chunks)} 个片段")
    skipped = skipped_documents()
    if skipped:
        print(f"注意：{len(skipped)} 个文件无法解析，已跳过：")
        for item in skipped[:5]:
            print(f"  - {item}")
    mode_label, _ = describe_mode(getattr(engine, "mode", "bm25"))
    print(f"检索模式：{mode_label}")
    if pipeline is None:
        print("AI 回答：未配置（设置 CAMPUS_RAG_* 环境变量后重启即可启用）")
    else:
        print("AI 回答：已启用")
    print("按 Ctrl+C 停止。")

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        while not stop.is_set():
            stop.wait(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        print("\n服务已停止。")

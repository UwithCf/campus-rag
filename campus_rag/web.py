"""零依赖 Web 界面：基于标准库 http.server。"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import __version__
from .engine import SearchEngine
from .llm import LLMError
from .query import describe_mode
from .rag import RAGPipeline

STATIC_DIR = Path(__file__).parent / "static"
INDEX_FILE = STATIC_DIR / "index.html"
MAX_BODY_BYTES = 64_000
MAX_QUESTION_CHARS = 500


def _json_bytes(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def make_handler(engine: SearchEngine, pipeline: RAGPipeline | None):
    """为每个服务器实例绑定检索内核，避免全局状态。"""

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
                        "documents": len(engine.documents),
                        "chunks": len(engine.chunks),
                        "llm": pipeline is not None,
                        "mode": getattr(engine, "mode", "bm25"),
                        "max_question_chars": MAX_QUESTION_CHARS,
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
                results = engine.search(query, top_k=top_k)
                elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

                payload = {
                    "query": query,
                    "results": [asdict(result) for result in results],
                    "elapsed_ms": elapsed_ms,
                }
                expand = getattr(engine, "expand", None)
                if callable(expand):
                    expanded = expand(query)
                    if expanded != query:
                        payload["expanded_query"] = expanded
                self._send_json(payload)
                return

            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/ask":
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

            started = time.perf_counter()
            try:
                answer = pipeline.answer(question)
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
                "elapsed_ms": elapsed_ms,
            }
            expand = getattr(getattr(pipeline, "engine", None), "expand", None)
            if callable(expand):
                expanded = expand(question)
                if expanded != question:
                    payload["expanded_query"] = expanded
            self._send_json(payload)

        def log_message(self, format: str, *args) -> None:
            print(f"[web] {self.address_string()} {format % args}")

    return CampusRAGHandler


def serve(
    engine: SearchEngine,
    host: str = "127.0.0.1",
    port: int = 8000,
    pipeline: RAGPipeline | None = None,
) -> None:
    """启动 Web 服务，阻塞直到 Ctrl+C。"""
    server = ThreadingHTTPServer((host, port), make_handler(engine, pipeline))
    print(f"校园知识库 Web 界面：http://{host}:{port}")
    print(f"已加载 {len(engine.documents)} 篇文档 / {len(engine.chunks)} 个片段")
    mode_label, _ = describe_mode(getattr(engine, "mode", "bm25"))
    print(f"检索模式：{mode_label}")
    if pipeline is None:
        print("AI 回答：未配置（设置 CAMPUS_RAG_* 环境变量后重启即可启用）")
    else:
        print("AI 回答：已启用")
    print("按 Ctrl+C 停止。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        server.server_close()

"""PythonAnywhere / 通用 WSGI 入口。

PythonAnywhere 的 Web 页把 WSGI configuration file 指向仓库根目录的
``pythonanywhere_wsgi.py``，后者导入本模块的 ``application``。

这里把基于 ``http.server`` 的请求处理器桥接成 WSGI callable：**复用**
``make_handler`` 的全部路由逻辑，不重新实现接口，避免两边行为漂移。
"""

from __future__ import annotations

import io
import sys
from http import HTTPStatus
from pathlib import Path

from .engine import SearchEngine
from .hybrid import HybridSearchEngine
from .llm import LLMClient, LLMConfig
from .query import ConversationalSearchEngine, ExpandedSearchEngine
from .rag import RAGPipeline
from .web import MAX_BODY_BYTES, make_handler

# PythonAnywhere 加载 WSGI 时工作目录不一定是仓库根，显式补 sys.path。
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_DATA_DIR = _PROJECT_ROOT / "data"
_CHUNK_SIZE = 300


def build_engine():
    """构造与 CLI ``--web --hybrid`` 一致的检索内核。"""
    base = SearchEngine(_DATA_DIR, chunk_size=_CHUNK_SIZE)
    engine = ExpandedSearchEngine(HybridSearchEngine(base))
    return ConversationalSearchEngine(engine)


def build_pipeline(engine):
    """配置了大模型环境变量时启用 AI 回答，否则只提供检索。"""
    config = LLMConfig.from_env()
    return RAGPipeline(engine, LLMClient(config)) if config else None


def _make_wsgi_handler(handler_cls):
    """把 BaseHTTPRequestHandler 的输出重定向到内存，供 WSGI 取用。"""

    class WSGIHandler(handler_cls):
        def __init__(self, environ):
            self._environ = environ
            self._status = "200 OK"
            self._headers = []
            self._body = bytearray()

            method = environ.get("REQUEST_METHOD", "GET").upper()
            path = environ.get("PATH_INFO", "") or "/"
            query = environ.get("QUERY_STRING", "")
            if query:
                path = f"{path}?{query}"

            self.command = method
            self.path = path
            self.requestline = f"{method} {path} HTTP/1.1"
            self.client_address = (
                environ.get("REMOTE_ADDR", "127.0.0.1"),
                int(environ.get("REMOTE_PORT", 0) or 0),
            )

            # web.py 只用 headers.get(...)，普通 dict 足够
            self.headers = {}
            for key, value in environ.items():
                if key.startswith("HTTP_"):
                    self.headers[key[5:].replace("_", "-").title()] = value
            if "CONTENT_TYPE" in environ:
                self.headers["Content-Type"] = environ["CONTENT_TYPE"]
            if "CONTENT_LENGTH" in environ:
                self.headers["Content-Length"] = environ["CONTENT_LENGTH"]

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            stream = environ.get("wsgi.input")
            # 必须在 web.py 校验 Content-Length 之前就限制读取量：否则 WSGI
            # 层会先按声明的长度把超大请求体整个读进内存，64KB 上限形同虚设。
            # 超限时不读取，交给 web.py 返回统一的 400。
            if method == "POST" and 0 < length <= MAX_BODY_BYTES and stream is not None:
                self.rfile = io.BytesIO(stream.read(length))
            else:
                self.rfile = io.BytesIO(b"")

            # _send_json / _send_html 写的是 self.wfile；指向自己就直接捕获。
            self.wfile = self

        def write(self, data):
            self._body.extend(data)
            return len(data)

        def flush(self):
            return None

        def send_response(self, code, message=None):
            # web.py 只用标准状态码；message 为兼容基类签名而保留。
            self._status = f"{code} {HTTPStatus(code).phrase}"

        def send_header(self, key, value):
            self._headers.append((key, str(value)))

        def end_headers(self):
            return None

        def log_message(self, fmt, *args):
            # PythonAnywhere 平台自己记录访问日志，这里不再重复打印。
            return None

    return WSGIHandler


def create_application(engine, pipeline=None):
    """返回 WSGI callable；测试可注入替身内核，不必依赖真实数据。"""

    handler_cls = _make_wsgi_handler(make_handler(engine, pipeline))

    def application(environ, start_response):
        handler = handler_cls(environ)
        method = environ.get("REQUEST_METHOD", "GET").upper()
        try:
            if method == "GET":
                handler.do_GET()
            elif method == "POST":
                handler.do_POST()
            else:
                handler._send_json({"error": "method not allowed"}, status=405)
        except Exception as exc:  # 不把内部异常堆栈暴露给访客
            body = ('{"error": "internal server error: ' + type(exc).__name__ + '"}').encode(
                "utf-8"
            )
            handler._status = "500 Internal Server Error"
            handler._headers = [
                ("Content-Type", "application/json; charset=utf-8"),
                ("Content-Length", str(len(body))),
            ]
            handler._body = bytearray(body)
        start_response(handler._status, handler._headers)
        return [bytes(handler._body)]

    return application


_engine = build_engine()
application = create_application(_engine, build_pipeline(_engine))

"""PythonAnywhere WSGI 适配层测试。

这里不启动真实服务器：直接构造 WSGI environ 调用 ``application``，
验证它复用了 web.py 的全部路由、正确捕获响应，并且不会把异常堆栈
暴露给访客。
"""

import importlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from wsgiref.util import setup_testing_defaults

from campus_rag import wsgi
from campus_rag.bm25 import SearchResult
from campus_rag.engine import SearchEngine
from campus_rag.llm import LLMConfig
from campus_rag.rag import RAGAnswer
from campus_rag.web import make_handler


def call(app, method="GET", path="/", body=None, headers=None, environ_extra=None):
    environ = {}
    setup_testing_defaults(environ)
    environ["REQUEST_METHOD"] = method
    environ["PATH_INFO"], _, query = path.partition("?")
    environ["QUERY_STRING"] = query
    if body is not None:
        environ["CONTENT_TYPE"] = "application/json"
        environ["CONTENT_LENGTH"] = str(len(body))
        environ["wsgi.input"] = io.BytesIO(body)
    for key, value in (headers or {}).items():
        environ["HTTP_" + key.upper().replace("-", "_")] = value
    if environ_extra:
        environ.update(environ_extra)

    captured = {}

    def start_response(status, response_headers):
        captured["status"] = status
        captured["headers"] = dict(response_headers)

    payload = b"".join(app(environ, start_response))
    return captured["status"], captured["headers"], payload


class FakePipeline:
    def answer(self, question, top_k=3, history=None):
        return RAGAnswer(
            answer="根据资料，奖学金需要成绩优良 [1]。",
            sources=[
                SearchResult(
                    text="申请奖学金需要成绩优良。",
                    source="手册.txt",
                    index=0,
                    score=9.9,
                )
            ],
            citations=(1,),
        )


class BrokenEngine:
    documents = []
    chunks = []

    def search(self, query, top_k=3):
        raise RuntimeError("检索内核爆炸")


class WSGIAdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "手册.txt").write_text(
            "申请奖学金需要成绩优良，综合素质测评排名靠前。", encoding="utf-8"
        )
        cls.engine = SearchEngine(root)
        # 用 staticmethod 包装，避免闭包被当成实例方法绑定而多传一个 self。
        cls.app = staticmethod(wsgi.create_application(cls.engine, None))
        cls.llm_app = staticmethod(wsgi.create_application(cls.engine, FakePipeline()))
        cls.broken_app = staticmethod(wsgi.create_application(BrokenEngine(), None))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_index_page(self):
        status, headers, body = call(self.app, path="/")
        self.assertEqual(status, "200 OK")
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn("校园知识库问答助手", body.decode("utf-8"))

    def test_health(self):
        status, _, body = call(self.app, path="/api/health")
        self.assertEqual(status, "200 OK")
        payload = json.loads(body)
        self.assertEqual(payload["documents"], 1)
        self.assertFalse(payload["llm"])

    def test_search_with_query_and_session_header(self):
        status, _, body = call(
            self.app,
            path="/api/search?q=奖学金&k=1",
            headers={"X-Session-Id": "s1"},
        )
        self.assertEqual(status, "200 OK")
        payload = json.loads(body)
        self.assertEqual(len(payload["results"]), 1)
        self.assertEqual(payload["query"], "奖学金")

    def test_search_requires_query(self):
        status, _, body = call(self.app, path="/api/search")
        self.assertEqual(status, "400 Bad Request")
        self.assertIn("error", json.loads(body))

    def test_unknown_get(self):
        status, _, _ = call(self.app, path="/api/nope")
        self.assertEqual(status, "404 Not Found")

    def test_ask_without_pipeline(self):
        status, _, body = call(
            self.app,
            method="POST",
            path="/api/ask",
            body='{"question": "奖学金"}'.encode(),
        )
        self.assertEqual(status, "503 Service Unavailable")
        self.assertIn("未配置", json.loads(body)["error"])

    def test_ask_with_pipeline(self):
        status, _, body = call(
            self.llm_app,
            method="POST",
            path="/api/ask",
            body='{"question": "奖学金"}'.encode(),
            headers={"X-Session-Id": "s1"},
        )
        self.assertEqual(status, "200 OK")
        payload = json.loads(body)
        self.assertIn("成绩优良", payload["answer"])
        self.assertEqual(payload["turns"], 1)

    def test_reset(self):
        status, _, body = call(self.llm_app, method="POST", path="/api/reset")
        self.assertEqual(status, "200 OK")
        self.assertEqual(json.loads(body)["status"], "ok")

    def test_unknown_post(self):
        status, _, _ = call(self.app, method="POST", path="/api/nope", body=b"{}")
        self.assertEqual(status, "404 Not Found")

    def test_unsupported_method(self):
        status, _, body = call(self.app, method="PUT", path="/")
        self.assertEqual(status, "405 Method Not Allowed")
        self.assertIn("error", json.loads(body))

    def test_invalid_content_length(self):
        status, _, body = call(
            self.llm_app,
            method="POST",
            path="/api/ask",
            body='{"question": "奖学金"}'.encode(),
            environ_extra={"CONTENT_LENGTH": "abc"},
        )
        self.assertEqual(status, "400 Bad Request")
        self.assertIn("请求体无效", json.loads(body)["error"])

    def test_missing_body(self):
        status, _, body = call(self.llm_app, method="POST", path="/api/ask")
        self.assertEqual(status, "400 Bad Request")
        self.assertIn("请求体无效", json.loads(body)["error"])

    def test_oversized_body_is_rejected_before_reading(self):
        """Content-Length 超限时 WSGI 层不能先读入内存。"""

        class GuardStream(io.BytesIO):
            def read(self, *args):
                raise AssertionError("超限请求体不应被读取")

        environ = {}
        setup_testing_defaults(environ)
        environ["REQUEST_METHOD"] = "POST"
        environ["PATH_INFO"] = "/api/ask"
        environ["CONTENT_TYPE"] = "application/json"
        environ["CONTENT_LENGTH"] = str(wsgi.MAX_BODY_BYTES + 1)
        environ["wsgi.input"] = GuardStream(b"x" * 10)
        captured = {}

        def start_response(status, response_headers):
            captured["status"] = status

        payload = b"".join(self.llm_app(environ, start_response))
        self.assertEqual(captured["status"], "400 Bad Request")
        self.assertIn("请求体无效", json.loads(payload)["error"])

    def test_internal_error_is_masked(self):
        status, headers, body = call(self.broken_app, path="/api/search?q=奖学金")
        self.assertEqual(status, "500 Internal Server Error")
        self.assertEqual(headers["Content-Type"], "application/json; charset=utf-8")
        payload = json.loads(body)
        self.assertIn("RuntimeError", payload["error"])
        self.assertNotIn("爆炸", payload["error"])

    def test_security_headers_are_preserved(self):
        _, headers, _ = call(self.app, path="/api/health")
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])

    def test_capture_stream_noops(self):
        """web.py 不调用 flush/log_message，直接验证两个桥接空操作。"""
        environ = {}
        setup_testing_defaults(environ)
        handler_cls = wsgi._make_wsgi_handler(make_handler(self.engine, None))
        handler = handler_cls(environ)
        self.assertIsNone(handler.flush())
        self.assertIsNone(handler.log_message("%s", "noop"))
        self.assertEqual(handler.write(b"ok"), 2)
        self.assertEqual(bytes(handler._body), b"ok")


class BuildTest(unittest.TestCase):
    def test_build_pipeline_without_config(self):
        with mock.patch.object(wsgi.LLMConfig, "from_env", return_value=None):
            self.assertIsNone(wsgi.build_pipeline(object()))

    def test_build_pipeline_with_config(self):
        config = LLMConfig(api_key="k", base_url="https://example.test", model="m")
        with mock.patch.object(wsgi.LLMConfig, "from_env", return_value=config):
            pipeline = wsgi.build_pipeline(object())
        self.assertIsNotNone(pipeline)
        self.assertEqual(pipeline.llm.config, config)

    def test_module_import_adds_project_root_to_sys_path(self):
        """覆盖模块级 sys.path 补入分支；reload 后恢复原模块状态。"""
        root = str(Path(wsgi.__file__).resolve().parent.parent)
        saved = list(sys.path)
        try:
            sys.path[:] = [item for item in sys.path if item != root]
            reloaded = importlib.reload(wsgi)
            self.assertIn(root, sys.path)
            self.assertIsNotNone(reloaded.application)
        finally:
            sys.path[:] = saved
            importlib.reload(wsgi)


if __name__ == "__main__":
    unittest.main()

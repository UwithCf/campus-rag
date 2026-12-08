import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from campus_rag.bm25 import SearchResult
from campus_rag.engine import SearchEngine
from campus_rag.query import ExpandedSearchEngine
from campus_rag.rag import RAGAnswer
from campus_rag.web import MAX_QUESTION_CHARS, cloud_host_port, make_handler


class FakePipeline:
    def answer(self, question, top_k=3):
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


class FakeInvalidCitationPipeline(FakePipeline):
    def answer(self, question, top_k=3):
        return RAGAnswer(
            answer="根据资料，奖学金需要成绩优良 [1]，另见 [3]。",
            sources=[
                SearchResult(
                    text="申请奖学金需要成绩优良。",
                    source="手册.txt",
                    index=0,
                    score=9.9,
                )
            ],
            citations=(1, 3),
            invalid_citations=(3,),
        )


def start_server(engine, pipeline):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, pipeline))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def http_request(port, path, method="GET", payload=None):
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")

    # Windows 上偶发 ConnectionAbortedError(10053)：系统在高频建连/断开时
    # 主动中止套接字，与被测代码无关。重试一次即可，避免 CI 因系统抖动变红。
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8")
        except (ConnectionError, TimeoutError):
            if attempt == 1:
                raise
    raise AssertionError("unreachable")


def http_headers(port, path):
    url = f"http://127.0.0.1:{port}{path}"
    for attempt in range(2):
        try:
            with urllib.request.urlopen(url, timeout=10) as response:
                return response.status, dict(response.headers)
        except (ConnectionError, TimeoutError):
            # 同 http_request：Windows 偶发连接中止，重试一次
            if attempt == 1:
                raise
    raise AssertionError("unreachable")


class WebTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "手册.txt").write_text(
            "申请奖学金需要成绩优良，综合素质测评排名靠前。", encoding="utf-8"
        )
        cls.engine = SearchEngine(root)
        cls.server, cls.thread = start_server(cls.engine, None)
        cls.port = cls.server.server_address[1]
        cls.llm_server, cls.llm_thread = start_server(cls.engine, FakePipeline())
        cls.llm_port = cls.llm_server.server_address[1]
        cls.invalid_server, cls.invalid_thread = start_server(
            cls.engine, FakeInvalidCitationPipeline()
        )
        cls.invalid_port = cls.invalid_server.server_address[1]
        cls.expanded_server, cls.expanded_thread = start_server(
            ExpandedSearchEngine(cls.engine), None
        )
        cls.expanded_port = cls.expanded_server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        for server in (
            cls.server,
            cls.llm_server,
            cls.invalid_server,
            cls.expanded_server,
        ):
            server.shutdown()
            server.server_close()
        cls.tmp.cleanup()

    def test_index_page(self):
        status, body = http_request(self.port, "/")
        self.assertEqual(status, 200)
        self.assertIn("campus-rag", body)
        self.assertIn("校园知识库问答助手", body)

    def test_security_headers(self):
        status, headers = http_headers(self.port, "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertEqual(
            headers["Permissions-Policy"],
            "camera=(), microphone=(), geolocation=()",
        )

    def test_server_header_hides_python_version(self):
        _, headers = http_headers(self.port, "/api/health")
        self.assertTrue(headers["Server"].startswith("campus-rag/"))
        self.assertNotIn("Python", headers["Server"])

    def test_health(self):
        status, body = http_request(self.port, "/api/health")
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["documents"], 1)
        self.assertGreaterEqual(payload["chunks"], 1)
        self.assertFalse(payload["llm"])
        self.assertEqual(payload["mode"], "bm25")
        self.assertEqual(payload["max_question_chars"], MAX_QUESTION_CHARS)

    def test_search(self):
        status, body = http_request(
            self.port, "/api/search?q=%E5%A5%96%E5%AD%A6%E9%87%91&k=1"
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(len(payload["results"]), 1)
        self.assertEqual(payload["results"][0]["source"], "手册.txt")
        self.assertGreaterEqual(payload["elapsed_ms"], 0)
        self.assertNotIn("expanded_query", payload)

    def test_search_requires_query(self):
        status, body = http_request(self.port, "/api/search")
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(body))

    def test_search_rejects_overlong_query(self):
        status, body = http_request(
            self.port, "/api/search?q=" + "a" * (MAX_QUESTION_CHARS + 1)
        )
        self.assertEqual(status, 400)
        self.assertIn("问题过长", json.loads(body)["error"])

    def test_search_reports_query_expansion(self):
        status, body = http_request(
            self.expanded_port,
            "/api/search?q=" + urllib.parse.quote("挂科"),
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertIn("不及格", payload["expanded_query"])

    def test_health_reports_expanded_mode(self):
        status, body = http_request(self.expanded_port, "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["mode"], "bm25+expand")

    def test_unknown_path(self):
        status, _ = http_request(self.port, "/api/nope")
        self.assertEqual(status, 404)

    def test_ask_without_llm_returns_503(self):
        status, body = http_request(
            self.port, "/api/ask", method="POST", payload={"question": "奖学金"}
        )
        self.assertEqual(status, 503)
        self.assertIn("未配置", json.loads(body)["error"])

    def test_ask_with_pipeline(self):
        status, body = http_request(
            self.llm_port, "/api/ask", method="POST", payload={"question": "奖学金"}
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertIn("成绩优良", payload["answer"])
        self.assertEqual(payload["sources"][0]["source"], "手册.txt")
        self.assertEqual(payload["citations"], [1])
        self.assertEqual(payload["invalid_citations"], [])

    def test_ask_reports_invalid_citations(self):
        status, body = http_request(
            self.invalid_port,
            "/api/ask",
            method="POST",
            payload={"question": "奖学金"},
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["citations"], [1, 3])
        self.assertEqual(payload["invalid_citations"], [3])

    def test_ask_rejects_empty_question(self):
        status, body = http_request(
            self.llm_port, "/api/ask", method="POST", payload={"question": "  "}
        )
        self.assertEqual(status, 400)
        self.assertIn("不能为空", json.loads(body)["error"])

    def test_ask_rejects_overlong_question(self):
        status, body = http_request(
            self.llm_port,
            "/api/ask",
            method="POST",
            payload={"question": "a" * (MAX_QUESTION_CHARS + 1)},
        )
        self.assertEqual(status, 400)
        self.assertIn("问题过长", json.loads(body)["error"])

class CloudConfigTest(unittest.TestCase):
    """云平台适配：必须能读 PORT 环境变量并监听 0.0.0.0。

    这一条如果错了，部署到 Render/Railway 会表现为"服务起来了但平台
    探不到"，本地一切正常，很难排查。
    """

    def setUp(self):
        self.saved = {key: os.environ.get(key) for key in ("PORT", "HOST")}
        for key in ("PORT", "HOST"):
            os.environ.pop(key, None)

    def tearDown(self):
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_local_default_is_loopback(self):
        self.assertEqual(cloud_host_port(), ("127.0.0.1", 8000))

    def test_platform_port_triggers_all_interfaces(self):
        os.environ["PORT"] = "10000"
        self.assertEqual(cloud_host_port(), ("0.0.0.0", 10000))

    def test_explicit_args_win(self):
        os.environ["PORT"] = "10000"
        self.assertEqual(
            cloud_host_port("127.0.0.1", 9000), ("127.0.0.1", 9000)
        )

    def test_invalid_port_raises_clear_error(self):
        os.environ["PORT"] = "not-a-port"
        with self.assertRaises(ValueError) as context:
            cloud_host_port()
        self.assertIn("PORT", str(context.exception))

    def test_custom_host_env_is_respected(self):
        os.environ["PORT"] = "8080"
        os.environ["HOST"] = "0.0.0.0"
        self.assertEqual(cloud_host_port(), ("0.0.0.0", 8080))


if __name__ == "__main__":
    unittest.main()

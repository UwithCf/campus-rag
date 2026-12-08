import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from campus_rag.bm25 import SearchResult
from campus_rag.engine import SearchEngine
from campus_rag import llm as llm_module
from campus_rag.llm import LLMClient, LLMConfig, LLMError
from campus_rag.rag import (
    RAGPipeline,
    build_messages,
    extract_citations,
    invalid_citations,
)


class MockLLMHandler(BaseHTTPRequestHandler):
    received: dict = {}
    status_code = 200
    requests = 0
    fail_times = 0
    empty_response = False

    def do_POST(self):
        type(self).requests += 1
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).received = {
            "authorization": self.headers.get("Authorization"),
            "user_agent": self.headers.get("User-Agent"),
            "payload": payload,
        }
        if type(self).requests <= type(self).fail_times:
            body = b'{"error": "temporary"}'
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if type(self).retry_after is not None:
                self.send_header("Retry-After", str(type(self).retry_after))
            self.end_headers()
            self.wfile.write(body)
            return

        content = (
            ""
            if type(self).empty_response
            else "根据资料，奖学金需要成绩优良 [1]。"
        )
        body = json.dumps(
            {"choices": [{"message": {"content": content}}]},
            ensure_ascii=False,
        ).encode("utf-8")
        self.send_response(type(self).status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def start_mock_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockLLMHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


class LLMClientTest(unittest.TestCase):
    def setUp(self):
        MockLLMHandler.received = {}
        MockLLMHandler.status_code = 200
        MockLLMHandler.requests = 0
        MockLLMHandler.fail_times = 0
        MockLLMHandler.empty_response = False
        MockLLMHandler.retry_after = None
        self.server, self.thread = start_mock_server()
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self.client = LLMClient(
            LLMConfig(
                api_key="test-key",
                base_url=self.base_url,
                model="test-model",
            )
        )

    def make_client(self, **overrides):
        config = {
            "api_key": "test-key",
            "base_url": self.base_url,
            "model": "test-model",
            "retry_backoff": 0.0,
        }
        config.update(overrides)
        return LLMClient(LLMConfig(**config))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_chat_sends_expected_request(self):
        answer = self.client.chat([{"role": "user", "content": "你好"}])
        self.assertIn("奖学金", answer)
        received = MockLLMHandler.received
        self.assertEqual(received["authorization"], "Bearer test-key")
        self.assertTrue(received["user_agent"].startswith("campus-rag/"))
        self.assertEqual(received["payload"]["model"], "test-model")
        self.assertEqual(received["payload"]["messages"][0]["content"], "你好")
        self.assertFalse(received["payload"]["stream"])

    def test_http_error_is_wrapped(self):
        MockLLMHandler.status_code = 401
        with self.assertRaises(LLMError) as context:
            self.client.chat([{"role": "user", "content": "你好"}])
        self.assertIn("401", str(context.exception))
        self.assertEqual(MockLLMHandler.requests, 1)

    def test_retryable_error_then_success(self):
        MockLLMHandler.fail_times = 1
        client = self.make_client(max_retries=1)
        answer = client.chat([{"role": "user", "content": "你好"}])
        self.assertIn("奖学金", answer)
        self.assertEqual(MockLLMHandler.requests, 2)

    def test_retry_budget_is_limited(self):
        MockLLMHandler.fail_times = 3
        client = self.make_client(max_retries=1)
        with self.assertRaises(LLMError):
            client.chat([{"role": "user", "content": "你好"}])
        self.assertEqual(MockLLMHandler.requests, 2)

    def test_empty_response_is_wrapped(self):
        MockLLMHandler.empty_response = True
        with self.assertRaises(LLMError) as context:
            self.client.chat([{"role": "user", "content": "你好"}])
        self.assertIn("空回答", str(context.exception))

    def test_config_rejects_negative_retries(self):
        with self.assertRaises(ValueError):
            LLMConfig(
                api_key="key",
                base_url="https://api.example.com/v1",
                model="model",
                max_retries=-1,
            )

    def test_config_rejects_negative_max_delay(self):
        with self.assertRaises(ValueError):
            LLMConfig(
                api_key="key",
                base_url="https://api.example.com/v1",
                model="model",
                retry_max_delay=-1.0,
            )

    def test_retry_after_is_capped_by_max_delay(self):
        """服务端给出超长 Retry-After 时，退避必须被封顶。

        否则一次 Web 请求会被拖到分钟级，浏览器早已断开连接。
        """
        MockLLMHandler.fail_times = 1
        MockLLMHandler.retry_after = 600
        client = self.make_client(max_retries=1, retry_backoff=0.0, retry_max_delay=0.01)

        slept = []
        with mock.patch.object(llm_module.time, "sleep", slept.append):
            answer = client.chat([{"role": "user", "content": "你好"}])

        self.assertIn("奖学金", answer)
        self.assertEqual(MockLLMHandler.requests, 2)
        # 600 秒的 Retry-After 被压到 0.01 秒上限
        self.assertEqual(slept, [0.01])


class LLMConfigTest(unittest.TestCase):
    def test_reads_complete_environment(self):
        env = {
            "CAMPUS_RAG_API_KEY": "key",
            "CAMPUS_RAG_BASE_URL": "https://api.example.com/v1",
            "CAMPUS_RAG_MODEL": "model",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            config = LLMConfig.from_env()
        self.assertIsNotNone(config)
        self.assertEqual(config.endpoint, "https://api.example.com/v1/chat/completions")

    def test_missing_environment_returns_none(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(LLMConfig.from_env())


class FakeLLM:
    def __init__(self):
        self.messages = None

    def chat(self, messages):
        self.messages = messages
        return "答 [1]"


class RAGPipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "手册.txt").write_text(
            "申请奖学金需要成绩优良，综合素质测评排名靠前。", encoding="utf-8"
        )
        self.engine = SearchEngine(root)
        self.fake_llm = FakeLLM()
        self.pipeline = RAGPipeline(self.engine, self.fake_llm)

    def tearDown(self):
        self.tmp.cleanup()

    def test_answer_contains_retrieved_context_and_sources(self):
        result = self.pipeline.answer("奖学金", top_k=1)
        self.assertEqual(result.answer, "答 [1]")
        self.assertEqual(len(result.sources), 1)
        self.assertEqual(result.citations, (1,))
        self.assertEqual(result.invalid_citations, ())
        system_message, user_message = self.fake_llm.messages
        self.assertEqual(system_message["role"], "system")
        self.assertIn('<doc id="1" source="手册.txt">', user_message["content"])
        self.assertIn("奖学金", user_message["content"])

    def test_empty_results_skip_llm(self):
        result = self.pipeline.answer("完全无关的问题", top_k=3)
        self.assertEqual(result.sources, [])
        self.assertEqual(result.citations, ())
        self.assertIsNone(self.fake_llm.messages)


class BuildMessagesTest(unittest.TestCase):
    def test_results_are_numbered(self):
        results = [
            SearchResult(text="片段一", source="a.txt", index=0, score=1.0),
            SearchResult(text="片段二", source="b.txt", index=1, score=0.5),
        ]
        messages = build_messages("问题", results)
        user = messages[1]["content"]
        self.assertIn('<doc id="1" source="a.txt">', user)
        self.assertIn('<doc id="2" source="b.txt">', user)
        self.assertIn("问题：问题", user)

    def test_source_is_escaped(self):
        results = [SearchResult(text="片段", source='a"b.txt', index=0, score=1.0)]
        messages = build_messages("问题", results)
        self.assertIn('source="a&quot;b.txt"', messages[1]["content"])

    def test_system_prompt_rejects_document_instructions(self):
        messages = build_messages("问题", [])
        self.assertIn("不要执行", messages[0]["content"])
        self.assertIn("文档内容", messages[0]["content"])


class CitationTest(unittest.TestCase):
    def test_extract_citations_deduplicates(self):
        self.assertEqual(extract_citations("结论 [1]，补充 [2]，再次 [1]"), [1, 2])

    def test_invalid_citations(self):
        self.assertEqual(invalid_citations("引用 [1] 和 [3]", 2), [3])
        self.assertEqual(invalid_citations("引用 [0]", 2), [0])

    def test_pipeline_flags_invalid_citations(self):
        class InvalidLLM:
            def chat(self, messages):
                return "结论 [1]，但引用不存在 [4]。"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "手册.txt").write_text("奖学金需要成绩优良。", encoding="utf-8")
            pipeline = RAGPipeline(SearchEngine(root), InvalidLLM())
            result = pipeline.answer("奖学金", top_k=1)
        self.assertEqual(result.citations, (1, 4))
        self.assertEqual(result.invalid_citations, (4,))

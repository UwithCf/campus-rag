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
from campus_rag.llm import LLMClient, LLMConfig, LLMError
from campus_rag.rag import RAGPipeline, build_messages


class MockLLMHandler(BaseHTTPRequestHandler):
    received: dict = {}
    status_code = 200

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).received = {
            "authorization": self.headers.get("Authorization"),
            "payload": payload,
        }
        body = json.dumps(
            {
                "choices": [
                    {"message": {"content": "根据资料，奖学金需要成绩优良 [1]。"}}
                ]
            },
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
        self.server, self.thread = start_mock_server()
        port = self.server.server_address[1]
        config = LLMConfig(
            api_key="test-key",
            base_url=f"http://127.0.0.1:{port}/v1",
            model="test-model",
        )
        self.client = LLMClient(config)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_chat_sends_expected_request(self):
        answer = self.client.chat([{"role": "user", "content": "你好"}])
        self.assertIn("奖学金", answer)
        received = MockLLMHandler.received
        self.assertEqual(received["authorization"], "Bearer test-key")
        self.assertEqual(received["payload"]["model"], "test-model")
        self.assertEqual(received["payload"]["messages"][0]["content"], "你好")
        self.assertFalse(received["payload"]["stream"])

    def test_http_error_is_wrapped(self):
        MockLLMHandler.status_code = 401
        with self.assertRaises(LLMError) as context:
            self.client.chat([{"role": "user", "content": "你好"}])
        self.assertIn("401", str(context.exception))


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
        system_message, user_message = self.fake_llm.messages
        self.assertEqual(system_message["role"], "system")
        self.assertIn("[1] 来源：手册.txt", user_message["content"])
        self.assertIn("奖学金", user_message["content"])

    def test_empty_results_skip_llm(self):
        result = self.pipeline.answer("完全无关的问题", top_k=3)
        self.assertEqual(result.sources, [])
        self.assertIsNone(self.fake_llm.messages)


class BuildMessagesTest(unittest.TestCase):
    def test_results_are_numbered(self):
        results = [
            SearchResult(text="片段一", source="a.txt", index=0, score=1.0),
            SearchResult(text="片段二", source="b.txt", index=1, score=0.5),
        ]
        messages = build_messages("问题", results)
        user = messages[1]["content"]
        self.assertIn("[1] 来源：a.txt", user)
        self.assertIn("[2] 来源：b.txt", user)
        self.assertIn("问题：问题", user)

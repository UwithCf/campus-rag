import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from campus_rag import llm as llm_module
from campus_rag.bm25 import SearchResult
from campus_rag.confidence import Confidence, ConfidenceReport
from campus_rag.engine import SearchEngine
from campus_rag.llm import LLMClient, LLMConfig, LLMError
from campus_rag.rag import (
    NO_ANSWER,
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
    retry_after = None
    malformed: str | None = None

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

        content = "" if type(self).empty_response else "根据资料，奖学金需要成绩优良 [1]。"
        body = (
            type(self).malformed
            if type(self).malformed is not None
            else json.dumps(
                {"choices": [{"message": {"content": content}}]},
                ensure_ascii=False,
            )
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
        MockLLMHandler.malformed = None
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

    def test_config_rejects_negative_backoff(self):
        with self.assertRaises(ValueError):
            LLMConfig(
                api_key="key",
                base_url="https://api.example.com/v1",
                model="model",
                retry_backoff=-0.5,
            )

    def test_parse_retry_after_ignores_http_date(self):
        """RFC 7231 允许 Retry-After 是 HTTP 日期，这里只认秒数。"""
        self.assertIsNone(llm_module._parse_retry_after("Wed, 21 Oct 2026 07:28:00 GMT"))
        self.assertIsNone(llm_module._parse_retry_after(""))
        self.assertIsNone(llm_module._parse_retry_after(None))

    def test_parse_retry_after_never_negative(self):
        self.assertEqual(llm_module._parse_retry_after("-5"), 0.0)
        self.assertEqual(llm_module._parse_retry_after("3"), 3.0)

    def test_connection_error_is_retried_then_wrapped(self):
        """网络不通属于可重试错误，用满次数后抛出最后一次的 LLMError。"""
        client = self.make_client(
            base_url="http://127.0.0.1:1/v1",
            max_retries=1,
            retry_backoff=0.0,
            timeout=1.0,
        )
        with self.assertRaises(LLMError) as context:
            client.chat([{"role": "user", "content": "你好"}])
        self.assertIn("无法连接大模型接口", str(context.exception))

    def test_malformed_json_is_wrapped(self):
        """返回体不是约定的 JSON 结构时，报错要指明无法解析。"""
        MockLLMHandler.malformed = '{"choices": []}'
        try:
            with self.assertRaises(LLMError) as context:
                self.client.chat([{"role": "user", "content": "你好"}])
        finally:
            MockLLMHandler.malformed = None
        self.assertIn("无法解析大模型返回", str(context.exception))
        self.assertEqual(MockLLMHandler.requests, 1)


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

    def test_strict_mode_refuses_without_calling_llm(self):
        """严格模式：置信度为 NONE 时直接拒答，一次大模型都不调。

        注意要构造"**有检索结果**但置信度为 NONE"的情形：如果一条都没检索到，
        走的是更早的 ``if not results`` 分支，测不到 ``strict`` 这一段。
        所以问题必须能命中片段（这里用"奖学金"），只把置信度压到 NONE。
        """
        with mock.patch.object(
            RAGPipeline,
            "_confidence",
            return_value=ConfidenceReport(
                level=Confidence.NONE, score=1.2, coverage=0.0, gap=0.0, reason="不在资料范围内"
            ),
        ):
            result = self.pipeline.answer("奖学金", top_k=1, strict=True)
        self.assertTrue(result.refused)
        self.assertEqual(result.answer, NO_ANSWER)
        self.assertEqual(result.sources, [])
        self.assertIsNone(self.fake_llm.messages)

    def test_strict_mode_still_answers_in_scope_question(self):
        """严格模式不能把库内问题也拒掉——否则这个开关没法用。"""
        result = self.pipeline.answer("奖学金", top_k=1, strict=True)
        self.assertFalse(result.refused)
        self.assertEqual(result.answer, "答 [1]")

    def test_low_confidence_note_reaches_llm_in_default_mode(self):
        """宽松模式下低置信度不拒答，但要让模型看到"证据薄弱"的提示。

        这里直接给检索结果打一个低分并把置信度定为 LOW：否则能否触发
        取决于 BM25 在小语料上的打分，测试会随分词细节漂移。
        """
        with mock.patch.object(
            RAGPipeline,
            "_confidence",
            return_value=ConfidenceReport(
                level=Confidence.LOW, score=1.2, coverage=0.3, gap=0.1, reason="分差偏低"
            ),
        ):
            result = self.pipeline.answer("奖学金", top_k=1)
        self.assertFalse(result.refused)
        self.assertIsNotNone(self.fake_llm.messages)
        self.assertIn("相关度偏低", self.fake_llm.messages[-1]["content"])
        self.assertIs(result.confidence, Confidence.LOW)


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

    def test_low_confidence_appends_caution_hint(self):
        """低置信度时要在 Prompt 里明说"资料可能不相关，答不了就别猜"。

        这是宽松策略的核心：不硬拦，但要让模型知道当前证据薄弱。
        如果这句提示丢了，宽松模式就退化成"无论多不相关都强行作答"。
        """
        results = [SearchResult(text="片段", source="a.txt", index=0, score=0.1)]
        messages = build_messages("问题", results, low_confidence=True)
        user = messages[-1]["content"]
        self.assertIn("相关度偏低", user)
        self.assertIn("无法确定", user)

    def test_high_confidence_has_no_caution_hint(self):
        results = [SearchResult(text="片段", source="a.txt", index=0, score=9.0)]
        messages = build_messages("问题", results, low_confidence=False)
        self.assertNotIn("相关度偏低", messages[-1]["content"])

    def test_history_is_interleaved_before_current_question(self):
        """历史必须按 user/assistant 交替排在当前问题之前，顺序错了模型会串轮。"""
        messages = build_messages(
            "那会开除吗",
            [SearchResult(text="片段", source="a.txt", index=0, score=9.0)],
            history=[("作弊怎么处理", "记过 [1]"), ("会影响毕业吗", "会 [1]")],
        )
        self.assertEqual(
            [m["role"] for m in messages],
            ["system", "user", "assistant", "user", "assistant", "user"],
        )
        self.assertEqual(messages[1]["content"], "作弊怎么处理")
        self.assertEqual(messages[2]["content"], "记过 [1]")
        self.assertEqual(messages[4]["content"], "会 [1]")
        self.assertIn("那会开除吗", messages[-1]["content"])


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

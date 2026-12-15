"""审计修复回归：会话并发隔离、strict 入口接入。"""

import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from wsgiref.util import setup_testing_defaults

from campus_rag import cli, wsgi
from campus_rag.bm25 import BM25, SearchResult, tokenize
from campus_rag.engine import SearchEngine
from campus_rag.query import ConversationalSearchEngine
from campus_rag.rag import ConversationalRAG, RAGAnswer, RAGPipeline, _accepts_strict
from campus_rag.web import SessionStore, make_handler


class RecordingLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return "根据资料回答 [1]。"


class OutOfScopeEngine:
    """检索有结果、但置信度评估为 NONE 的引擎，用来验证 strict 硬拒答分支。"""

    mode = "bm25"
    documents = ["申请奖学金需要成绩优良"]
    chunks = ["申请奖学金需要成绩优良"]

    def __init__(self):
        self.bm25 = BM25([tokenize(self.documents[0])])

    def search(self, query, top_k=3):
        return [
            SearchResult(
                text=self.documents[0],
                source="手册.txt",
                index=0,
                score=9.9,
            )
        ]

    def bm25_scores(self, query, top_k=3):
        return [0.0]


def post(port, path, question, session=None, extra=None):
    payload = {"question": question}
    if extra:
        payload.update(extra)
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method="POST")
    request.add_header("Content-Type", "application/json")
    if session is not None:
        request.add_header("X-Session-Id", session)
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(f"HTTP {exc.code}: {exc.read().decode('utf-8')}") from exc
        except (ConnectionError, TimeoutError):
            if attempt == 1:
                raise
    raise AssertionError("unreachable")


def call_wsgi(app, method, path, body=None, headers=None):
    environ = {}
    setup_testing_defaults(environ)
    environ["REQUEST_METHOD"] = method
    environ["PATH_INFO"], _, environ["QUERY_STRING"] = path.partition("?")
    if body is not None:
        environ["CONTENT_TYPE"] = "application/json"
        environ["CONTENT_LENGTH"] = str(len(body))
        environ["wsgi.input"] = io.BytesIO(body)
    for key, value in (headers or {}).items():
        environ["HTTP_" + key.upper().replace("-", "_")] = value
    captured = {}

    def start_response(status, response_headers):
        captured["status"] = status

    raw = b"".join(app(environ, start_response))
    return captured["status"], json.loads(raw.decode("utf-8"))


class ForkIsolationTest(unittest.TestCase):
    def test_engine_fork_has_independent_followup_state(self):
        base = OutOfScopeEngine()
        original = ConversationalSearchEngine(base)
        original.remember("甲的第一问")
        original.last_resolved = "甲补全后的问句"

        forked = original.fork()
        self.assertIs(forked.base, base)
        self.assertIsNone(forked.previous_question)
        self.assertIsNone(forked.last_resolved)

        forked.remember("乙的第一问")
        forked.last_resolved = "乙补全后的问句"
        self.assertEqual(original.previous_question, "甲的第一问")
        self.assertEqual(original.last_resolved, "甲补全后的问句")

        forked.reset()
        self.assertIsNone(forked.previous_question)
        self.assertEqual(original.previous_question, "甲的第一问")

    def test_pipeline_fork_shares_llm_and_falls_back(self):
        llm = RecordingLLM()
        pipeline = RAGPipeline(ConversationalSearchEngine(OutOfScopeEngine()), llm)
        forked = pipeline.fork()
        self.assertIs(forked.llm, llm)
        self.assertIsNot(forked.engine, pipeline.engine)
        self.assertIs(forked.engine.base, pipeline.engine.base)

        plain = RAGPipeline(OutOfScopeEngine(), llm)
        self.assertIs(plain.fork().engine, plain.engine)

    def test_session_store_gives_each_session_its_own_engine(self):
        pipeline = RAGPipeline(ConversationalSearchEngine(OutOfScopeEngine()), RecordingLLM())
        store = SessionStore(pipeline)
        a = store.get("A")
        b = store.get("B")
        self.assertIsNot(a.pipeline, b.pipeline)
        self.assertIsNot(a.pipeline.engine, b.pipeline.engine)
        self.assertIs(a.pipeline.llm, b.pipeline.llm)

        a.pipeline.engine.remember("A 的上文")
        b.pipeline.engine.remember("B 的上文")
        self.assertEqual(a.pipeline.engine.previous_question, "A 的上文")
        self.assertEqual(b.pipeline.engine.previous_question, "B 的上文")

    def test_non_forkable_pipeline_is_still_shared(self):
        class MinimalPipeline:
            def answer(self, question, top_k=3):
                return RAGAnswer(answer="ok", sources=[])

        pipeline = MinimalPipeline()
        store = SessionStore(pipeline)
        self.assertIs(store.get("A").pipeline, store.get("B").pipeline)


class StrictWiringTest(unittest.TestCase):
    def test_accepts_strict(self):
        self.assertTrue(_accepts_strict(RAGPipeline(OutOfScopeEngine(), RecordingLLM())))

        class NoAnswer:
            answer = None

        self.assertFalse(_accepts_strict(NoAnswer()))

        class KwargsPipeline:
            def answer(self, question, **kwargs):
                return RAGAnswer(answer="ok", sources=[])

        self.assertTrue(_accepts_strict(KwargsPipeline()))

    def test_conversation_ask_passes_strict_and_refuses(self):
        llm = RecordingLLM()
        conversation = ConversationalRAG(RAGPipeline(OutOfScopeEngine(), llm))
        answer = conversation.ask("量子纠缠实验怎么做", strict=True)
        self.assertTrue(answer.refused)
        self.assertEqual(llm.calls, [])
        self.assertEqual(conversation.history, [])

        answer = conversation.ask("量子纠缠实验怎么做")
        self.assertFalse(answer.refused)
        self.assertEqual(len(llm.calls), 1)

    def test_ask_degrades_when_pipeline_has_no_strict(self):
        class MinimalPipeline:
            def answer(self, question, top_k=3):
                return RAGAnswer(answer="ok", sources=[])

        conversation = ConversationalRAG(MinimalPipeline())
        self.assertEqual(conversation.ask("任意问题", strict=True).answer, "ok")

    def test_strict_works_without_history_support(self):
        class StrictOnlyPipeline:
            def __init__(self):
                self.seen = []

            def answer(self, question, top_k=3, strict=False):
                self.seen.append(strict)
                return RAGAnswer(answer="ok", sources=[])

        pipeline = StrictOnlyPipeline()
        conversation = ConversationalRAG(pipeline)
        conversation.ask("任意问题", strict=True)
        self.assertEqual(pipeline.seen, [True])

    def test_cli_parser_has_strict_flag(self):
        self.assertFalse(cli.build_parser().parse_args(["问题"]).strict)
        self.assertTrue(cli.build_parser().parse_args(["问题", "--strict"]).strict)

    def test_cli_answer_passes_strict_from_main(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        Path(self.tmp.name, "手册.txt").write_text("奖学金要成绩优良", encoding="utf-8")
        keys = ("CAMPUS_RAG_API_KEY", "CAMPUS_RAG_BASE_URL", "CAMPUS_RAG_MODEL")
        saved = {key: os.environ.get(key) for key in keys}
        try:
            os.environ["CAMPUS_RAG_API_KEY"] = "test-key"
            os.environ["CAMPUS_RAG_BASE_URL"] = "https://example.invalid/v4"
            os.environ["CAMPUS_RAG_MODEL"] = "test-model"
            with mock.patch.object(cli, "print_answer", return_value=0) as answer:
                code = cli.main(["--data", self.tmp.name, "--answer", "--strict", "量子纠缠"])
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        self.assertEqual(code, 0)
        self.assertTrue(answer.call_args.kwargs["strict"])

    def test_cli_print_answer_strict_refuses_without_calling_llm(self):
        llm = RecordingLLM()
        pipeline = RAGPipeline(OutOfScopeEngine(), llm)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.print_answer(
                pipeline, "量子纠缠实验怎么做", 3, json_output=True, strict=True
            )
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["refused"])
        self.assertEqual(payload["confidence"], "none")
        self.assertEqual(llm.calls, [])


class StrictHTTPTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.llm = RecordingLLM()
        cls.engine = OutOfScopeEngine()
        cls.pipeline = RAGPipeline(cls.engine, cls.llm)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.engine, cls.pipeline))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def test_json_strict_refuses(self):
        self.llm.calls.clear()
        payload = post(
            self.port,
            "/api/ask",
            "量子纠缠实验怎么做",
            session="json-strict",
            extra={"strict": True},
        )
        self.assertTrue(payload["refused"])
        self.assertEqual(payload["confidence"], "none")
        self.assertEqual(self.llm.calls, [])

    def test_query_param_strict_refuses(self):
        self.llm.calls.clear()
        payload = post(
            self.port,
            "/api/ask?strict=1",
            "量子纠缠实验怎么做",
            session="query-strict",
            extra={"strict": False},
        )
        self.assertTrue(payload["refused"])
        self.assertEqual(self.llm.calls, [])

    def test_default_mode_still_answers(self):
        self.llm.calls.clear()
        payload = post(self.port, "/api/ask", "量子纠缠实验怎么做", session="loose")
        self.assertFalse(payload["refused"])
        self.assertEqual(len(self.llm.calls), 1)

    def test_wsgi_query_param_strict_refuses(self):
        self.llm.calls.clear()
        app = wsgi.create_application(self.engine, self.pipeline)
        status, payload = call_wsgi(
            app,
            "POST",
            "/api/ask?strict=true",
            body=json.dumps({"question": "量子纠缠实验怎么做"}).encode("utf-8"),
            headers={"X-Session-Id": "wsgi-strict"},
        )
        self.assertEqual(status, "200 OK")
        self.assertTrue(payload["refused"])
        self.assertEqual(self.llm.calls, [])


class ConcurrentFollowupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "手册.txt").write_text(
            "奖学金申请需要成绩优良，考试作弊会被记过。", encoding="utf-8"
        )
        (root / "食堂.txt").write_text("食堂早餐六点半开始，晚餐五点半结束。", encoding="utf-8")
        cls.engine = ConversationalSearchEngine(SearchEngine(root))
        cls.pipeline = RAGPipeline(cls.engine, RecordingLLM())
        cls.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(cls.engine.base, cls.pipeline)
        )
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.tmp.cleanup()

    def test_interleaved_followups_do_not_cross_talk(self):
        """两个会话在首次提问后同时追问，各自只能拿到自己的上文。

        修复前所有会话共用一个 ConversationalSearchEngine，第二次追问会
        读到另一个会话刚写入的 previous_question，造成串话。
        """
        barrier = threading.Barrier(2)
        results = {}
        errors = []

        def run(session, first, followup):
            try:
                results[f"{session}_first"] = post(self.port, "/api/ask", first, session=session)
                barrier.wait(timeout=15)
                results[f"{session}_follow"] = post(
                    self.port, "/api/ask", followup, session=session
                )
            except Exception as exc:  # 线程里不能吞掉断言，交给主线程汇总
                errors.append(exc)

        threads = [
            threading.Thread(target=run, args=("A", "奖学金申请条件", "那作弊呢")),
            threading.Thread(target=run, args=("B", "食堂几点开门", "那晚餐呢")),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        self.assertEqual(errors, [])
        a = results["A_follow"]
        b = results["B_follow"]
        self.assertIn("resolved_query", a)
        self.assertIn("resolved_query", b)
        self.assertTrue(a["resolved_query"].startswith("那作弊呢"))
        self.assertIn("奖学金申请条件", a["resolved_query"])
        self.assertNotIn("食堂几点开门", a["resolved_query"])
        self.assertTrue(b["resolved_query"].startswith("那晚餐呢"))
        self.assertIn("食堂几点开门", b["resolved_query"])
        self.assertNotIn("奖学金申请条件", b["resolved_query"])

    def test_state_is_isolated_after_requests(self):
        store = SessionStore(self.pipeline)
        a = store.get("iso-A")
        b = store.get("iso-B")
        a.pipeline.engine.remember("甲的上文")
        self.assertIsNone(b.pipeline.engine.previous_question)
        b.pipeline.engine.remember("乙的上文")
        self.assertEqual(a.pipeline.engine.previous_question, "甲的上文")
        self.assertEqual(b.pipeline.engine.previous_question, "乙的上文")


if __name__ == "__main__":
    unittest.main()

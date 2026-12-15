"""Web 层的补充测试：会话存储、错误分支、置信度展示与启动流程。

``test_web.py`` 覆盖的是"正常请求能拿到正确响应"；这里覆盖的是那些
平时走不到、出问题时又最难排查的分支：会话淘汰、非法请求体、大模型
报错、静态页面缺失，以及 ``serve()`` 的启动/停机流程。
"""

import contextlib
import http.client
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from campus_rag import web
from campus_rag.bm25 import SearchResult
from campus_rag.engine import SearchEngine
from campus_rag.llm import LLMError
from campus_rag.rag import RAGAnswer
from campus_rag.web import (
    MAX_BODY_BYTES,
    SESSION_HEADER,
    SessionStore,
    _assess_query,
    make_handler,
    serve,
)


def sample_source():
    return SearchResult(text="申请奖学金需要成绩优良。", source="手册.txt", index=0, score=9.9)


class HistoryPipeline:
    """接受 history 的 pipeline，用来验证多轮会话真的记了东西。"""

    def __init__(self):
        self.seen = []

    def answer(self, question, top_k=3, history=None):
        self.seen.append(list(history or []))
        return RAGAnswer(
            answer=f"回答：{question} [1]。",
            sources=[sample_source()],
            citations=(1,),
        )


class ErrorPipeline:
    def answer(self, question, top_k=3, history=None):
        raise LLMError("接口返回 401")


class BlockingPipeline:
    """在 answer 里阻塞，用来制造"会话正在处理请求"的状态。"""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def answer(self, question, top_k=3, history=None):
        self.started.set()
        self.release.wait(timeout=10)
        return RAGAnswer(answer="ok [1]。", sources=[sample_source()], citations=(1,))


class ExpandingPipeline:
    """engine 带 expand 和 last_resolved，用来覆盖响应里的两个可选字段。"""

    def __init__(self, engine):
        self.engine = engine

    def answer(self, question, top_k=3, history=None):
        return RAGAnswer(answer="ok [1]。", sources=[sample_source()], citations=(1,))


class SameExpandEngine:
    def __init__(self, engine):
        self._engine = engine
        self.documents = engine.documents
        self.chunks = engine.chunks

    def expand(self, query):
        return query

    def search(self, query, top_k=3):
        return self._engine.search(query, top_k=top_k)

    def bm25_scores(self, query, top_k=3):
        return self._engine.bm25_scores(query, top_k=top_k)


class BrokenScoringEngine:
    bm25 = object()

    def bm25_scores(self, query, top_k=3):
        raise TypeError("接口不兼容")


def start_server(engine, pipeline):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, pipeline))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def request(port, path, method="GET", payload=None, headers=None):
    # 中文直接放进 URL 会被 http.client 以 ascii 编码抛出 UnicodeEncodeError，
    # 这里统一按百分号编码，与浏览器行为一致。
    path = urllib.parse.quote(path, safe="/?=&%:;,+")
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None

    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        req.add_header(key, value)
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def raw_post(port, path, *, content_length=None, body=b""):
    """手写请求头，绕过 urllib 对 Content-Length 的自动修正。"""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.putrequest("POST", path)
        if content_length is not None:
            connection.putheader("Content-Length", str(content_length))
        connection.endheaders()
        if body:
            connection.send(body)
        response = connection.getresponse()
        return response.status, response.read().decode("utf-8")
    finally:
        connection.close()


class SessionStoreTest(unittest.TestCase):
    def setUp(self):
        self.pipeline = HistoryPipeline()
        self.store = SessionStore(self.pipeline, max_sessions=2)

    def test_same_session_returns_same_conversation(self):
        first = self.store.get("abc")
        self.assertIs(self.store.get("abc"), first)

    def test_missing_header_returns_isolated_one_shot_sessions(self):
        """匿名请求各自独立：不缓存、不共享历史，每次都是新的一次性会话。"""
        first = self.store.get(None)
        second = self.store.get("")
        third = self.store.get("   ")
        self.assertIsNot(first, second)
        self.assertIsNot(second, third)
        self.assertEqual(first.max_turns, 0)
        self.assertEqual(second.max_turns, 0)
        self.assertEqual(third.max_turns, 0)
        self.assertEqual(len(self.store), 0)

    def test_anonymous_conversation_does_not_record_history(self):
        conversation = self.store.get(None)
        conversation.ask("第一个问题")
        self.assertEqual(conversation.history, [])

    def test_busy_session_is_not_evicted(self):
        pipeline = BlockingPipeline()
        store = SessionStore(pipeline, max_sessions=2)
        first = store.get("a")
        worker = threading.Thread(target=first.ask, args=("问题",))
        worker.start()
        try:
            self.assertTrue(pipeline.started.wait(timeout=5))
            store.get("b")
            store.get("c")
            self.assertIs(store.get("a"), first)
            self.assertNotIn("b", store._conversations)
            self.assertIn("c", store._conversations)
            self.assertEqual(len(store), 2)
        finally:
            pipeline.release.set()
            worker.join(timeout=5)

    def test_all_busy_sessions_temporarily_exceed_limit(self):
        pipeline = BlockingPipeline()
        store = SessionStore(pipeline, max_sessions=1)
        first = store.get("a")
        worker = threading.Thread(target=first.ask, args=("问题",))
        worker.start()
        try:
            self.assertTrue(pipeline.started.wait(timeout=5))
            store.get("b")
            # 唯一的旧会话正在处理，宁可不淘汰也不丢它的历史
            self.assertEqual(len(store), 2)
            self.assertIs(store.get("a"), first)
        finally:
            pipeline.release.set()
            worker.join(timeout=5)

    def test_lru_eviction_keeps_most_recent(self):
        self.store.get("a")
        self.store.get("b")
        self.store.get("a")  # 把 a 变成最近使用
        self.store.get("c")  # b 是现在最久未使用的
        self.assertEqual(len(self.store), 2)
        self.assertEqual(self.store._order, ["a", "c"])

    def test_reset_clears_one_session(self):
        self.store.get("abc")
        self.store.reset("abc")
        self.assertEqual(len(self.store), 0)

    def test_reset_unknown_session_is_safe(self):
        self.store.reset("nobody")
        self.assertEqual(len(self.store), 0)

    def test_reset_without_header_targets_anonymous(self):
        self.store.get(None)
        self.store.reset(None)
        self.assertEqual(len(self.store), 0)

    def test_zero_max_sessions_still_keeps_one(self):
        store = SessionStore(self.pipeline, max_sessions=0)
        store.get("a")
        store.get("b")
        self.assertEqual(len(store), 1)

    def test_history_is_recorded_for_history_aware_pipeline(self):
        conversation = self.store.get("abc")
        conversation.ask("第一个问题")
        conversation.ask("第二个问题")
        self.assertEqual(len(self.pipeline.seen[0]), 0)
        self.assertEqual(len(self.pipeline.seen[1]), 1)

    def test_history_disabled_for_pipeline_without_history(self):
        class Plain:
            def answer(self, question, top_k=3):
                return RAGAnswer(answer="ok", sources=[])

        store = SessionStore(Plain())
        conversation = store.get(None)
        conversation.ask("问题")
        self.assertEqual(conversation.max_turns, 0)


class AssessQueryTest(unittest.TestCase):
    def test_engine_without_scorer_returns_none(self):
        self.assertIsNone(_assess_query(object(), "奖学金", 3))

    def test_engine_without_index_returns_none(self):
        class OnlyScores:
            def bm25_scores(self, query, top_k=3):
                return []

        self.assertIsNone(_assess_query(OnlyScores(), "奖学金", 3))

    def test_scorer_failure_is_swallowed(self):
        self.assertIsNone(_assess_query(BrokenScoringEngine(), "奖学金", 3))

    def test_real_engine_returns_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.txt").write_text("申请奖学金需要成绩优良。", encoding="utf-8")
            engine = SearchEngine(Path(tmp))
            report = _assess_query(engine, "奖学金", 3)
            self.assertIsNotNone(report)


class HandlerErrorPathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "手册.txt").write_text("申请奖学金需要成绩优良。", encoding="utf-8")
        cls.engine = SearchEngine(root)
        cls.plain = start_server(cls.engine, None)
        cls.plain_port = cls.plain.server_address[1]
        cls.llm = start_server(cls.engine, HistoryPipeline())
        cls.llm_port = cls.llm.server_address[1]
        cls.broken = start_server(cls.engine, ErrorPipeline())
        cls.broken_port = cls.broken.server_address[1]
        cls.expanding = start_server(cls.engine, ExpandingPipeline(cls.engine))
        cls.expanding_port = cls.expanding.server_address[1]
        cls.same_expand = start_server(SameExpandEngine(cls.engine), None)
        cls.same_expand_port = cls.same_expand.server_address[1]

    @classmethod
    def tearDownClass(cls):
        for server in (
            cls.plain,
            cls.llm,
            cls.broken,
            cls.expanding,
            cls.same_expand,
        ):
            server.shutdown()
            server.server_close()
        cls.tmp.cleanup()

    def test_missing_index_file_returns_500(self):
        saved = web.INDEX_FILE
        web.INDEX_FILE = Path(self.tmp.name, "nope.html")
        try:
            status, body = request(self.plain_port, "/")
        finally:
            web.INDEX_FILE = saved
        self.assertEqual(status, 500)
        self.assertIn("缺失", json.loads(body)["error"])

    def test_non_numeric_k_falls_back_to_default(self):
        status, body = request(self.plain_port, "/api/search?q=奖学金&k=abc")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)["results"]), 1)

    def test_huge_k_is_capped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "big.txt").write_text(
                "\n\n".join(f"第{i}条规定：奖学金申请需要成绩优良。" for i in range(20)),
                encoding="utf-8",
            )
            engine = SearchEngine(root, chunk_size=20, overlap=0)
            self.assertGreater(len(engine.chunks), 10)
            server = start_server(engine, None)
            port = server.server_address[1]
            try:
                status, body = request(port, "/api/search?q=奖学金&k=999")
            finally:
                server.shutdown()
                server.server_close()
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)["results"]), 10)

    def test_search_reports_confidence(self):
        status, body = request(self.plain_port, "/api/search?q=奖学金")
        payload = json.loads(body)
        self.assertEqual(status, 200)
        self.assertIn("confidence", payload)
        self.assertIn("confidence_label", payload)

    def test_unchanged_expansion_is_not_reported(self):
        status, body = request(self.same_expand_port, "/api/search?q=奖学金")
        self.assertEqual(status, 200)
        self.assertNotIn("expanded_query", json.loads(body))

    def test_reset_endpoint_clears_session(self):
        request(
            self.llm_port,
            "/api/ask",
            method="POST",
            payload={"question": "奖学金"},
            headers={SESSION_HEADER: "s1"},
        )
        status, body = request(
            self.llm_port, "/api/reset", method="POST", headers={SESSION_HEADER: "s1"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ok")
        _, after = request(
            self.llm_port,
            "/api/ask",
            method="POST",
            payload={"question": "奖学金"},
            headers={SESSION_HEADER: "s1"},
        )
        self.assertEqual(json.loads(after)["turns"], 1)

    def test_reset_works_without_llm(self):
        status, body = request(self.plain_port, "/api/reset", method="POST")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ok")

    def test_unknown_post_path_is_404(self):
        status, body = request(self.plain_port, "/api/nope", method="POST")
        self.assertEqual(status, 404)

    def test_invalid_json_body_is_400(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.llm_port, timeout=10)
        try:
            connection.putrequest("POST", "/api/ask")
            connection.putheader("Content-Length", "7")
            connection.endheaders()
            connection.send(b"{broken")
            response = connection.getresponse()
            self.assertEqual(response.status, 400)
            self.assertIn("JSON 解析失败", json.loads(response.read())["error"])
        finally:
            connection.close()

    def test_non_object_json_is_400(self):
        status, body = request(self.llm_port, "/api/ask", method="POST", payload=[1, 2])
        self.assertEqual(status, 400)
        self.assertIn("JSON 解析失败", json.loads(body)["error"])

    def test_missing_content_length_is_400(self):
        status, body = raw_post(self.llm_port, "/api/ask")
        self.assertEqual(status, 400)

    def test_unparseable_content_length_is_400(self):
        status, _ = raw_post(self.llm_port, "/api/ask", content_length="abc")
        self.assertEqual(status, 400)

    def test_oversized_body_is_400(self):
        status, body = raw_post(self.llm_port, "/api/ask", content_length=MAX_BODY_BYTES + 1)
        self.assertEqual(status, 400)
        self.assertIn("请求体无效", json.loads(body)["error"])

    def test_llm_error_maps_to_502(self):
        status, body = request(
            self.broken_port, "/api/ask", method="POST", payload={"question": "奖学金"}
        )
        self.assertEqual(status, 502)
        self.assertIn("401", json.loads(body)["error"])

    def test_ask_reports_expansion_and_resolution(self):
        status, body = request(
            self.expanding_port,
            "/api/ask",
            method="POST",
            payload={"question": "奖学金"},
            headers={SESSION_HEADER: "expanding"},
        )
        payload = json.loads(body)
        self.assertEqual(status, 200)
        self.assertIn("turns", payload)
        self.assertEqual(payload["turns"], 1)

    def test_anonymous_requests_are_single_turn(self):
        """匿名请求不能共享多轮历史：每次 turns 都是 0，也不带历史给模型。"""
        pipeline = HistoryPipeline()
        server = start_server(self.engine, pipeline)
        port = server.server_address[1]
        try:
            first = request(
                port,
                "/api/ask",
                method="POST",
                payload={"question": "第一问"},
            )
            second = request(
                port,
                "/api/ask",
                method="POST",
                payload={"question": "第二问"},
            )
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(json.loads(first[1])["turns"], 0)
        self.assertEqual(json.loads(second[1])["turns"], 0)
        # 匿名请求传给模型的历史必须都是空的
        self.assertEqual(pipeline.seen, [[], []])

    def test_ask_unchanged_expansion_is_not_reported(self):
        """/api/ask 里 expand 可调用但改写结果与问题相同时，不能写入 expanded_query。

        注意 ``test_unchanged_expansion_is_not_reported`` 走的是 /api/search
        分支（web.py:220-224），命中的是另一份重复代码；这里必须让
        ``pipeline.engine.expand`` 真的可调用且返回原文，才能在
        web.py:298->300 处走到"相等 -> 不写字段"的那条分支。
        """
        same_engine = SameExpandEngine(self.engine)
        server = start_server(same_engine, ExpandingPipeline(same_engine))
        port = server.server_address[1]
        try:
            status, body = request(
                port,
                "/api/ask",
                method="POST",
                payload={"question": "奖学金"},
            )
        finally:
            server.shutdown()
            server.server_close()
        payload = json.loads(body)
        self.assertEqual(status, 200)
        self.assertNotIn("expanded_query", payload)
        self.assertEqual(payload["question"], "奖学金")
        self.assertEqual(payload["answer"], "ok [1]。")

    def test_multi_turn_counts_climb(self):
        headers = {SESSION_HEADER: "multi"}
        _, first = request(
            self.llm_port,
            "/api/ask",
            method="POST",
            payload={"question": "第一问"},
            headers=headers,
        )
        _, second = request(
            self.llm_port,
            "/api/ask",
            method="POST",
            payload={"question": "第二问"},
            headers=headers,
        )
        self.assertEqual(json.loads(first)["turns"], 1)
        self.assertEqual(json.loads(second)["turns"], 2)


class ExpandingPipelinePayloadTest(unittest.TestCase):
    """engine 同时提供 expand 与 last_resolved 时，响应要带上这两个字段。"""

    def setUp(self):
        class ResolvedEngine(SameExpandEngine):
            last_resolved = "作弊的处分 开除"

            def expand(self, query):
                return f"{query} 开除"

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "a.txt").write_text("考试作弊给予开除学籍处分。", encoding="utf-8")
        base = SearchEngine(root)
        resolved = ResolvedEngine(base)
        self.server = start_server(resolved, ExpandingPipeline(resolved))
        self.port = self.server.server_address[1]
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def test_payload_contains_expanded_and_resolved(self):
        status, body = request(self.port, "/api/ask", method="POST", payload={"question": "作弊"})
        payload = json.loads(body)
        self.assertEqual(status, 200)
        self.assertIn("expanded_query", payload)
        self.assertIn("开除", payload["expanded_query"])
        self.assertEqual(payload["resolved_query"], "作弊的处分 开除")


class ServeTest(unittest.TestCase):
    """``serve()`` 会阻塞到停止信号，这里用替身把停机条件提前满足。"""

    class FakeEvent:
        """替代 threading.Event 的替身，并记录自己是被第几个创建的。

        ``serve()`` 里会出现两个 Event：``stop``（第 1 个，serve 自己建）
        和 Thread 内部的 ``_started``（第 2 个）。要让 KeyboardInterrupt
        只发生在 ``stop.wait()`` 上，必须能区分实例。
        """

        created = []
        raise_on_first = False

        def __init__(self, *args, **kwargs):
            self.waits = 0
            self.set_called = False
            type(self).created.append(self)

        def set(self):
            self.set_called = True

        def is_set(self):
            return self.waits > 0

        def wait(self, timeout=None):
            if self.raise_on_first and self is type(self).created[0]:
                raise KeyboardInterrupt
            self.waits += 1
            return True

    class FakeServer:
        last = None

        def __init__(self, address, handler):
            self.address = address
            self.handler = handler
            self.served = False
            self.closed = False
            ServeTest.FakeServer.last = self

        def serve_forever(self):
            self.served = True

        def shutdown(self):
            self.closed = True

        def server_close(self):
            self.closed = True

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / "a.txt").write_text("申请奖学金需要成绩优良。", encoding="utf-8")
        self.engine = SearchEngine(root)

    def run_serve(self, pipeline=None, host=None, port=None):
        out = io.StringIO()
        self.FakeEvent.created = []
        self.FakeEvent.raise_on_first = False
        with (
            mock.patch.object(web, "ThreadingHTTPServer", self.FakeServer),
            mock.patch.object(web.threading, "Event", self.FakeEvent),
            contextlib.redirect_stdout(out),
        ):
            serve(self.engine, host=host, port=port, pipeline=pipeline)
        return out.getvalue(), self.FakeServer.last

    def test_starts_and_stops_cleanly(self):
        out, server = self.run_serve()
        self.assertTrue(server.closed)
        self.assertIn("http://127.0.0.1:8000", out)
        self.assertIn("按 Ctrl+C 停止", out)
        self.assertIn("服务已停止", out)

    def test_reports_llm_disabled(self):
        out, _ = self.run_serve()
        self.assertIn("AI 回答：未配置", out)

    def test_reports_llm_enabled(self):
        out, _ = self.run_serve(pipeline=HistoryPipeline())
        self.assertIn("AI 回答：已启用", out)

    def test_reports_skipped_files(self):
        with mock.patch.object(web, "skipped_documents", return_value=["坏.docx 无法解析"]):
            out, _ = self.run_serve()
        self.assertIn("1 个文件无法解析", out)
        self.assertIn("坏.docx", out)

    def test_explicit_host_and_port_are_used(self):
        out, server = self.run_serve(host="0.0.0.0", port=12345)
        self.assertEqual(server.address, ("0.0.0.0", 12345))
        self.assertIn("http://0.0.0.0:12345", out)

    def test_signal_registration_failure_is_ignored(self):
        """某些平台/线程里 signal.signal 会抛 ValueError，不能因此起不来。"""
        with mock.patch.object(web.signal, "signal", side_effect=ValueError("not main")):
            out, server = self.run_serve()
        self.assertTrue(server.closed)
        self.assertIn("服务已停止", out)

    def test_keyboard_interrupt_still_closes_server(self):
        """SIGINT 在部分平台走的是 KeyboardInterrupt 而非信号处理器。"""
        out = io.StringIO()
        self.FakeEvent.created = []
        self.FakeEvent.raise_on_first = True
        try:
            with (
                mock.patch.object(web, "ThreadingHTTPServer", self.FakeServer),
                mock.patch.object(web.threading, "Event", self.FakeEvent),
                contextlib.redirect_stdout(out),
            ):
                serve(self.engine)
        finally:
            self.FakeEvent.raise_on_first = False
        self.assertTrue(self.FakeServer.last.closed)
        self.assertIn("服务已停止", out.getvalue())


class FakeSignalModule:
    """假的标准库 signal 模块，只提供 serve() 用到的三个属性。

    直接 ``mock.patch.object(web.signal, ...)`` 会污染全局的 signal 模块；
    换成整个模块替身既能覆盖 ``getattr(signal, name, None)`` 取到 None 的
    分支，又不会干扰解释器真实的信号处理。
    """

    def __init__(self, sigterm=15, sigint=2):
        if sigterm is not None:
            self.SIGTERM = sigterm
        if sigint is not None:
            self.SIGINT = sigint
        self.registered = []

    def signal(self, signal_value, handler):
        self.registered.append((signal_value, handler))


class ServeSignalTest(unittest.TestCase):
    """覆盖 ``serve()`` 里信号注册与 ``_on_signal`` 处理器本身（web.py:354-359）。"""

    FakeEvent = ServeTest.FakeEvent
    FakeServer = ServeTest.FakeServer

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / "a.txt").write_text("申请奖学金需要成绩优良。", encoding="utf-8")
        self.engine = SearchEngine(root)

    def run_serve(self, fake_signal, pipeline=None):
        """跑一遍 serve()，返回（stdout, 假 signal 模块, stop 事件）。"""
        out = io.StringIO()
        self.FakeEvent.created = []
        self.FakeEvent.raise_on_first = False
        with (
            mock.patch.object(web, "ThreadingHTTPServer", self.FakeServer),
            mock.patch.object(web.threading, "Event", self.FakeEvent),
            mock.patch.object(web, "signal", fake_signal),
            contextlib.redirect_stdout(out),
        ):
            serve(self.engine, pipeline=pipeline)
        return out.getvalue(), fake_signal, self.FakeEvent.created[0]

    def test_sigterm_handler_sets_stop_event(self):
        """截获注册的 handler 并手动触发，断言它真的把 stop 事件置位。"""
        fake_signal = FakeSignalModule()
        _, _, stop_event = self.run_serve(fake_signal)

        # 注册阶段不应顺手 stop，否则下面的断言就失去意义
        self.assertFalse(stop_event.set_called)
        self.assertEqual(len(fake_signal.registered), 2)
        self.assertEqual([value for value, _ in fake_signal.registered], [15, 2])
        # 两个信号名注册的是同一个处理器
        handlers = {id(handler) for _, handler in fake_signal.registered}
        self.assertEqual(len(handlers), 1)

        handler = fake_signal.registered[0][1]
        self.assertFalse(stop_event.set_called)
        handler(15, None)
        self.assertTrue(stop_event.set_called)

    def test_missing_sigterm_still_registers_sigint(self):
        """SIGTERM 不存在时循环要继续到 SIGINT，只注册剩下那一个。"""
        fake_signal = FakeSignalModule(sigterm=None, sigint=2)
        self.assertFalse(hasattr(fake_signal, "SIGTERM"))

        out, fake_signal_after, stop_event = self.run_serve(fake_signal)

        self.assertEqual([value for value, _ in fake_signal_after.registered], [2])
        self.assertFalse(stop_event.set_called)
        self.assertIn("服务已停止", out)


class CloudHostPortExtraTest(unittest.TestCase):
    def setUp(self):
        self.saved = {key: web.os.environ.get(key) for key in ("PORT", "HOST")}
        for key in ("PORT", "HOST"):
            web.os.environ.pop(key, None)

    def tearDown(self):
        for key, value in self.saved.items():
            if value is None:
                web.os.environ.pop(key, None)
            else:
                web.os.environ[key] = value

    def test_host_env_alone_keeps_explicit_host(self):
        web.os.environ["HOST"] = "127.0.0.1"
        self.assertEqual(web.cloud_host_port(), ("127.0.0.1", 8000))

    def test_host_env_with_port_env(self):
        web.os.environ["HOST"] = "0.0.0.0"
        web.os.environ["PORT"] = "5000"
        self.assertEqual(web.cloud_host_port(), ("0.0.0.0", 5000))

    def test_explicit_port_only(self):
        web.os.environ["PORT"] = "1"
        self.assertEqual(web.cloud_host_port(port=7777), ("0.0.0.0", 7777))

    def test_blank_env_values_are_ignored(self):
        web.os.environ["PORT"] = "   "
        web.os.environ["HOST"] = "  "
        self.assertEqual(web.cloud_host_port(), ("127.0.0.1", 8000))


if __name__ == "__main__":
    unittest.main()

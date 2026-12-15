"""命令行入口的行为测试。

CLI 是项目的主入口，README 里所有示例都经由它；这里覆盖参数解析、
JSON 输出契约、错误码、交互模式，以及 `python -m campus_rag.cli` 的入口守卫。
"""

import contextlib
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from campus_rag import cli
from campus_rag.bm25 import SearchResult
from campus_rag.confidence import Confidence, ConfidenceReport
from campus_rag.document import PDFUnavailableError
from campus_rag.engine import SearchEngine
from campus_rag.llm import LLMError
from campus_rag.query import ConversationalSearchEngine, ExpandedSearchEngine
from campus_rag.rag import RAGAnswer


class CLITestCase(unittest.TestCase):
    """在临时知识库上跑 CLI，避免依赖仓库里的样例数据。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        (self.data / "手册.txt").write_text(
            "第四章 奖学金与助学金\n"
            "第九条 学校设立国家奖学金，标准为每生每年8000元。\n"
            "第十条 申请奖学金的基本条件包括学习成绩优良，综合素质测评排名靠前。\n",
            encoding="utf-8",
        )
        (self.data / "宿舍.txt").write_text(
            "宿舍严禁使用大功率电器，不得私拉电线。",
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *argv):
        """运行 CLI 并捕获标准输出/错误，返回 (code, stdout, stderr)。"""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["--data", str(self.data), *argv])
        return code, out.getvalue(), err.getvalue()


class ParserTest(unittest.TestCase):
    def test_defaults(self):
        args = cli.build_parser().parse_args(["奖学金"])
        self.assertEqual(args.top_k, 3)
        self.assertEqual(args.chunk_size, 300)
        self.assertFalse(args.hybrid)
        self.assertFalse(args.json)
        self.assertFalse(args.answer)

    def test_multiple_words_join_into_one_question(self):
        args = cli.build_parser().parse_args(["奖学金", "怎么", "申请"])
        self.assertEqual(args.question, ["奖学金", "怎么", "申请"])

    def test_version_exits_zero(self):
        with self.assertRaises(SystemExit) as context:
            cli.main(["--version"])
        self.assertEqual(context.exception.code, 0)


class SearchTest(CLITestCase):
    def test_text_output_contains_source(self):
        code, out, _ = self.run_cli("奖学金")
        self.assertEqual(code, 0)
        self.assertIn("问题：奖学金", out)
        self.assertIn("手册.txt", out)

    def test_json_output_is_valid_and_stable(self):
        code, out, _ = self.run_cli("奖学金", "--json")
        self.assertEqual(code, 0)
        payload = json.loads(out)

        # 契约字段必须存在，脚本依赖它们
        self.assertEqual(payload["question"], "奖学金")
        self.assertIn("mode", payload)
        self.assertIsInstance(payload["results"], list)
        self.assertTrue(payload["results"])

        first = payload["results"][0]
        for key in ("text", "source", "index", "score"):
            self.assertIn(key, first)
        self.assertEqual(first["source"], "手册.txt")

    def test_json_output_has_no_human_chrome(self):
        """JSON 模式下 stdout 必须是纯 JSON，不能混入标题或空行。"""
        _, out, _ = self.run_cli("奖学金", "--json")
        self.assertTrue(out.lstrip().startswith("{"))
        json.loads(out)  # 解析失败即说明混入了非 JSON 内容

    def test_no_result_still_succeeds(self):
        """检索不到时也必须正常退出，不能崩。

        注意：分词是“单字 + bigram”，中文里几乎任何句子都会和语料共享
        单个字（如“不”“的”），所以 BM25 通常仍会返回低分结果。这里只
        断言结构合法与退出码，不断言结果为空。
        """
        code, out, _ = self.run_cli("zzzzqqqxxx", "--json")
        self.assertEqual(code, 0)
        self.assertIsInstance(json.loads(out)["results"], list)

    def test_top_k_is_respected(self):
        _, out, _ = self.run_cli("奖学金", "--json", "--top-k", "1")
        self.assertEqual(len(json.loads(out)["results"]), 1)

    def test_expanded_query_is_reported(self):
        """口语词被改写时，JSON 里要能看出改写了什么。"""
        _, out, _ = self.run_cli("挂科", "--json")
        payload = json.loads(out)
        self.assertIn("expanded_query", payload)
        self.assertEqual(payload["expanded_query"], "挂科 不及格 补考 重修")

    def test_no_expand_disables_rewrite(self):
        _, out, _ = self.run_cli("挂科", "--json", "--no-expand")
        self.assertNotIn("expanded_query", json.loads(out))

    def test_hybrid_mode_is_reported(self):
        _, out, _ = self.run_cli("奖学金", "--json", "--hybrid")
        self.assertIn("hybrid", json.loads(out)["mode"])

    def test_cache_dir_creates_and_reuses_lsa_cache(self):
        """--cache-dir 要真的落到磁盘上：第一次写、第二次读。"""
        cache = Path(self.tmp.name) / "cache"
        self.run_cli("奖学金", "--hybrid", "--cache-dir", str(cache))
        files = list(cache.glob("lsa-*.json"))
        self.assertEqual(len(files), 1)

        # 缓存命中时结果必须和重新算一致，这里顺带验证第二次运行不报错
        before = files[0].read_bytes()
        _, out, _ = self.run_cli("奖学金", "--json", "--hybrid", "--cache-dir", str(cache))
        self.assertTrue(json.loads(out)["results"])
        self.assertEqual(files[0].read_bytes(), before)

    def test_cache_dir_without_hybrid_is_ignored(self):
        """只有混合检索有 LSA 索引；纯 BM25 模式不该生成缓存文件。"""
        cache = Path(self.tmp.name) / "cache"
        code, _, _ = self.run_cli("奖学金", "--cache-dir", str(cache))
        self.assertEqual(code, 0)
        self.assertFalse(cache.exists())


class AnswerTest(CLITestCase):
    """未配置 API 时，--answer 必须给出可操作的提示而不是崩溃。"""

    def setUp(self):
        super().setUp()
        self.saved = {
            key: os.environ.pop(key, None)
            for key in (
                "CAMPUS_RAG_API_KEY",
                "CAMPUS_RAG_BASE_URL",
                "CAMPUS_RAG_MODEL",
            )
        }

    def tearDown(self):
        for key, value in self.saved.items():
            if value is not None:
                os.environ[key] = value
        super().tearDown()

    def test_missing_env_returns_code_2_with_help(self):
        code, _, err = self.run_cli("奖学金", "--answer")
        self.assertEqual(code, 2)
        self.assertIn("CAMPUS_RAG_API_KEY", err)

    def test_json_mode_reports_missing_env(self):
        code, _, _ = self.run_cli("奖学金", "--answer", "--json")
        self.assertEqual(code, 2)

    def test_json_without_question_is_rejected(self):
        code, out, _ = self.run_cli("--json")
        self.assertEqual(code, 2)
        self.assertIn("error", json.loads(out))


# ------------------------------------------------------------------ 测试替身


def tmp_engine(testcase):
    """构造一个只有一条文档的真实检索器。"""
    tmp = tempfile.TemporaryDirectory()
    testcase.addCleanup(tmp.cleanup)
    root = Path(tmp.name)
    (root / "手册.txt").write_text("第十条 不及格需要补考或重修。", encoding="utf-8")
    return SearchEngine(root)


def sample_result(text="申请奖学金需要成绩优良。", source="手册.txt"):
    return SearchResult(text=text, source=source, index=0, score=9.9)


class BareEngine:
    """既没有查询改写、也没有 BM25 分数的检索器，用来走 CLI 的降级分支。

    真实链路里 ``main`` 总会套上 ``ExpandedSearchEngine`` /
    ``ConversationalSearchEngine``，但 ``print_results`` 要能单独接收任意
    检索器——这两个可选能力缺失时必须优雅退化，而不是抛 AttributeError。
    """

    mode = "bm25"

    def __init__(self, results=None):
        self.documents = []
        self.chunks = []
        self._results = list(results or [])

    def search(self, query, top_k=3):
        return self._results[:top_k]


class ScoredEngine(BareEngine):
    """带 BM25 分数的检索器；``boom=True`` 时模拟接口不兼容。"""

    def __init__(self, results=None, scores=None, boom=False):
        super().__init__(results)
        self._scores = scores or [1.0]
        self._boom = boom
        self.bm25 = object()

    def bm25_scores(self, query, top_k=3):
        if self._boom:
            raise AttributeError("故意失败，模拟不兼容的检索器")
        return self._scores


class FakePipeline:
    """最小 pipeline：只提供 answer，用来测 CLI 的问答输出。"""

    def __init__(self, engine, reply=None, error=None):
        self.engine = engine
        self.reply = reply
        self.error = error
        self.calls = []

    def answer(self, question, top_k=3):
        self.calls.append((question, top_k))
        if self.error is not None:
            raise self.error
        return self.reply


class PrintResultsTest(unittest.TestCase):
    def run_print(self, engine, question="奖学金", top_k=3, json_output=False):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            cli.print_results(engine, question, top_k, json_output=json_output)
        return out.getvalue(), err.getvalue()

    def test_engine_without_expand_and_scores_degrades(self):
        """既没有 expand 也没有 bm25_scores 时，什么都不能崩。"""
        out, _ = self.run_print(BareEngine([sample_result()]))
        self.assertIn("手册.txt", out)
        self.assertNotIn("查询改写", out)
        self.assertNotIn("【资料充分】", out)

    def test_no_result_message(self):
        out, _ = self.run_print(BareEngine([]))
        self.assertIn("没有检索到相关内容", out)

    def test_json_without_confidence_omits_field(self):
        out, _ = self.run_print(BareEngine([sample_result()]), json_output=True)
        self.assertNotIn("confidence", json.loads(out))

    def test_confidence_is_reported_when_available(self):
        report = ConfidenceReport(level=Confidence.HIGH, score=9.9, coverage=1.0, gap=1.0)
        with mock.patch.object(cli, "assess", return_value=report):
            out, _ = self.run_print(ScoredEngine([sample_result()]), json_output=True)
        payload = json.loads(out)
        self.assertEqual(payload["confidence"], "high")
        self.assertEqual(payload["confidence_label"], "资料充分")

    def test_low_confidence_hint_in_text_mode(self):
        report = ConfidenceReport(
            level=Confidence.LOW, score=1.0, coverage=0.1, gap=0.0, reason="覆盖不足"
        )
        with mock.patch.object(cli, "assess", return_value=report):
            out, _ = self.run_print(ScoredEngine([sample_result()]))
        self.assertIn("资料可能不足，结果可能不准确", out)

    def test_broken_scorer_is_silently_ignored(self):
        """置信度只是加分项：检索器的分数接口坏掉也不能把检索拖垮。"""
        out, _ = self.run_print(ScoredEngine([sample_result()], boom=True))
        self.assertIn("手册.txt", out)

    def test_expansion_terms_are_shown(self):
        class Expanding(BareEngine):
            def expand(self, query):
                return f"{query} 不及格 补考"

        out, _ = self.run_print(Expanding([sample_result()]))
        self.assertIn("查询改写：不及格 补考", out)

    def test_resolved_query_is_shown_for_follow_up(self):
        engine = BareEngine([sample_result()])
        engine.last_resolved = "那会开除吗 作弊的处分"
        out, _ = self.run_print(engine)
        self.assertIn("结合上文：那会开除吗 作弊的处分", out)

    def test_json_reports_resolved_query(self):
        engine = BareEngine([sample_result()])
        engine.last_resolved = "那会开除吗 作弊的处分"
        out, _ = self.run_print(engine, json_output=True)
        self.assertEqual(json.loads(out)["resolved_query"], "那会开除吗 作弊的处分")


class PrintAnswerTest(unittest.TestCase):
    def make_pipeline(self, **kwargs):
        return FakePipeline(BareEngine([sample_result()]), **kwargs)

    def run_answer(self, pipeline, question="奖学金", json_output=False, top_k=3):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.print_answer(pipeline, question, top_k, json_output=json_output)
        return code, out.getvalue(), err.getvalue()

    def test_text_answer_lists_sources(self):
        pipeline = self.make_pipeline(
            reply=RAGAnswer(
                answer="成绩优良即可 [1]。",
                sources=[sample_result()],
                citations=(1,),
            )
        )
        code, out, err = self.run_answer(pipeline)
        self.assertEqual(code, 0)
        self.assertIn("回答：", out)
        self.assertIn("依据：", out)
        self.assertIn("手册.txt", out)
        self.assertEqual(err, "")

    def test_refusal_prints_hint_to_stderr(self):
        pipeline = self.make_pipeline(
            reply=RAGAnswer(
                answer="根据现有资料无法确定。",
                sources=[],
                confidence=Confidence.NONE,
                refused=True,
            )
        )
        code, out, err = self.run_answer(pipeline)
        self.assertEqual(code, 0)
        self.assertIn("无法确定", out)
        self.assertIn("没有找到能回答这个问题的资料", err)

    def test_low_confidence_note(self):
        pipeline = self.make_pipeline(
            reply=RAGAnswer(
                answer="仅供参考 [1]。",
                sources=[sample_result()],
                citations=(1,),
                confidence=Confidence.LOW,
            )
        )
        _, _, err = self.run_answer(pipeline)
        self.assertIn("相关度偏低", err)

    def test_invalid_citations_warned(self):
        pipeline = self.make_pipeline(
            reply=RAGAnswer(
                answer="结论 [2]。",
                sources=[sample_result()],
                citations=(2,),
                invalid_citations=(2,),
            )
        )
        _, _, err = self.run_answer(pipeline)
        self.assertIn("引用了不存在的来源 [2]", err)

    def test_llm_error_returns_one_in_text_mode(self):
        pipeline = self.make_pipeline(error=LLMError("接口返回 401"))
        code, out, err = self.run_answer(pipeline)
        self.assertEqual(code, 1)
        self.assertIn("错误：接口返回 401", err)
        self.assertNotIn("回答：", out)

    def test_llm_error_returns_one_in_json_mode(self):
        pipeline = self.make_pipeline(error=LLMError("接口返回 401"))
        code, out, _ = self.run_answer(pipeline, json_output=True)
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out)["error"], "接口返回 401")

    def test_json_answer_contract(self):
        pipeline = self.make_pipeline(
            reply=RAGAnswer(
                answer="成绩优良即可 [1]。",
                sources=[sample_result()],
                citations=(1,),
            )
        )
        code, out, _ = self.run_answer(pipeline, json_output=True)
        self.assertEqual(code, 0)
        payload = json.loads(out)
        for key in (
            "question",
            "mode",
            "answer",
            "sources",
            "citations",
            "confidence",
            "refused",
        ):
            self.assertIn(key, payload)
        self.assertEqual(payload["citations"], [1])
        self.assertFalse(payload["refused"])

    def test_json_reports_query_expansion(self):
        class ExpandingPipeline(FakePipeline):
            def __init__(self):
                engine = BareEngine([sample_result()])
                engine.expand = lambda query: f"{query} 不及格"
                super().__init__(engine, reply=RAGAnswer(answer="ok [1]。", sources=[]))

        code, out, _ = self.run_answer(ExpandingPipeline(), json_output=True)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["expanded_query"], "奖学金 不及格")

    def test_text_answer_shows_expansion_terms(self):
        """文本模式下要告诉用户"系统把你的问题改写成了什么"。

        改写是隐式的：用户只输入"挂科"，系统实际按"挂科 不及格 补考 重修"
        检索。不打印出来，用户看到不相关的结果时无从判断是检索错了还是
        改写偏了。JSON 模式走 ``expanded_query`` 字段，文本模式走这一行。
        """

        class ExpandingPipeline(FakePipeline):
            def __init__(self):
                engine = BareEngine([sample_result()])
                engine.expand = lambda query: f"{query} 不及格 补考"
                super().__init__(engine, reply=RAGAnswer(answer="需要补考 [1]。", sources=[]))

        code, out, _ = self.run_answer(ExpandingPipeline())
        self.assertEqual(code, 0)
        self.assertIn("查询改写：不及格 补考", out)

    def test_text_answer_without_expansion_omits_that_line(self):
        """没有改写能力时不能打印一个空的"查询改写："。"""
        pipeline = self.make_pipeline(reply=RAGAnswer(answer="ok [1]。", sources=[]))
        _, out, _ = self.run_answer(pipeline)
        self.assertNotIn("查询改写", out)


class SkippedWarningTest(unittest.TestCase):
    def test_silent_when_nothing_skipped(self):
        err = io.StringIO()
        with (
            mock.patch.object(cli, "skipped_documents", return_value=[]),
            contextlib.redirect_stderr(err),
        ):
            cli._warn_skipped()
        self.assertEqual(err.getvalue(), "")

    def test_lists_at_most_five(self):
        skipped = [f"坏文件{i}.docx 无法解析" for i in range(8)]
        err = io.StringIO()
        with (
            mock.patch.object(cli, "skipped_documents", return_value=skipped),
            contextlib.redirect_stderr(err),
        ):
            cli._warn_skipped()
        text = err.getvalue()
        self.assertIn("8 个文件无法解析", text)
        self.assertIn("坏文件4.docx", text)
        self.assertNotIn("坏文件5.docx", text)


class InteractiveTest(unittest.TestCase):
    """交互模式只靠 input() 驱动，没人喂输入就永远跑不到；这里补上。"""

    def run_interactive(self, engine, inputs, top_k=3):
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(cli, "skipped_documents", return_value=[]),
            mock.patch("builtins.input", side_effect=inputs),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            cli.interactive(engine, top_k)
        return out.getvalue(), err.getvalue()

    def test_quit_with_q(self):
        out, _ = self.run_interactive(BareEngine([sample_result()]), ["q"])
        self.assertIn("输入 q 退出", out)
        self.assertIn("再见", out)

    def test_quit_on_eof(self):
        out, _ = self.run_interactive(BareEngine([]), [EOFError()])
        self.assertIn("再见", out)

    def test_quit_on_keyboard_interrupt(self):
        out, _ = self.run_interactive(BareEngine([]), [KeyboardInterrupt()])
        self.assertIn("再见", out)

    def test_question_is_answered_then_quit(self):
        out, _ = self.run_interactive(BareEngine([sample_result()]), ["奖学金", "quit"])
        self.assertIn("问题：奖学金", out)
        self.assertIn("手册.txt", out)

    def test_blank_line_is_ignored(self):
        out, _ = self.run_interactive(BareEngine([sample_result()]), ["   ", "exit"])
        self.assertNotIn("问题：", out)
        self.assertIn("再见", out)

    def test_new_resets_conversation(self):
        engine = ConversationalSearchEngine(BareEngine([sample_result()]))
        engine.remember("作弊的处分")
        out, _ = self.run_interactive(engine, ["new", "q"])
        self.assertIn("已开始新话题", out)
        self.assertIsNone(engine.previous_question)

    def test_new_on_plain_engine_is_a_noop(self):
        """非多轮引擎没有 reset，输入 new 不能崩，也不该打印“新话题”。"""
        out, _ = self.run_interactive(BareEngine([]), ["new", "q"])
        self.assertNotIn("已开始新话题", out)
        self.assertIn("再见", out)


class ExpandedQueryHelpersTest(unittest.TestCase):
    def test_expanded_query_returns_none_without_expand(self):
        self.assertIsNone(cli.expanded_query(BareEngine([]), "奖学金"))

    def test_expanded_query_returns_none_when_unchanged(self):
        engine = ExpandedSearchEngine(tmp_engine(self))
        self.assertIsNone(cli.expanded_query(engine, "奖学金"))

    def test_terms_are_extracted(self):
        engine = ExpandedSearchEngine(tmp_engine(self))
        self.assertEqual(cli.expansion_terms(engine, "挂科"), ["不及格", "补考", "重修"])

    def test_terms_empty_without_expand(self):
        self.assertEqual(cli.expansion_terms(BareEngine([]), "挂科"), [])


class MainErrorPathTest(CLITestCase):
    def test_missing_data_dir_exits_one(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = cli.main(["--data", str(self.data / "nope"), "奖学金"])
        self.assertEqual(code, 1)
        self.assertIn("文档目录不存在", err.getvalue())

    def test_pdf_unavailable_exits_one_with_hint(self):
        err = io.StringIO()
        with (
            mock.patch.object(cli, "SearchEngine", side_effect=PDFUnavailableError("请安装 pypdf")),
            contextlib.redirect_stderr(err),
        ):
            code = cli.main(["--data", str(self.data), "奖学金"])
        self.assertEqual(code, 1)
        self.assertIn("请安装 pypdf", err.getvalue())

    def test_empty_corpus_exits_one(self):
        empty = Path(self.tmp.name, "empty")
        empty.mkdir()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = cli.main(["--data", str(empty), "奖学金"])
        self.assertEqual(code, 1)
        self.assertIn("没有找到可用的", err.getvalue())

    def test_answer_without_question_exits_two(self):
        """配置齐全但没给问题：这是用法错误，必须退 2 而不是去调大模型。"""
        keys = ("CAMPUS_RAG_API_KEY", "CAMPUS_RAG_BASE_URL", "CAMPUS_RAG_MODEL")
        saved = {key: os.environ.get(key) for key in keys}
        try:
            os.environ["CAMPUS_RAG_API_KEY"] = "test-key"
            os.environ["CAMPUS_RAG_BASE_URL"] = "https://example.invalid/v4"
            os.environ["CAMPUS_RAG_MODEL"] = "test-model"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = cli.main(["--data", str(self.data), "--answer"])
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        self.assertEqual(code, 2)
        self.assertIn("--answer 需要提供问题", err.getvalue())

    def test_web_mode_delegates_to_serve(self):
        """--web 只是把控制权交给 serve；这一层不必真的起服务器。"""
        calls = []

        def fake_serve(engine, host=None, port=None, pipeline=None):
            calls.append((host, port, pipeline))

        with mock.patch("campus_rag.web.serve", fake_serve):
            code = cli.main(["--data", str(self.data), "--web", "--host", "0.0.0.0", "--port", "9"])
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "0.0.0.0")
        self.assertEqual(calls[0][1], 9)

    def test_answer_mode_returns_print_answer_code(self):
        """``--answer`` 的退出码由 ``print_answer`` 决定，不能一律返回 0。

        大模型接口失败时 ``print_answer`` 返回 1；如果这里把返回值吞掉，
        脚本调用方（CI、批处理）就看不到失败。
        """
        keys = ("CAMPUS_RAG_API_KEY", "CAMPUS_RAG_BASE_URL", "CAMPUS_RAG_MODEL")
        saved = {key: os.environ.get(key) for key in keys}
        try:
            os.environ["CAMPUS_RAG_API_KEY"] = "test-key"
            os.environ["CAMPUS_RAG_BASE_URL"] = "https://example.invalid/v4"
            os.environ["CAMPUS_RAG_MODEL"] = "test-model"
            with mock.patch.object(cli, "print_answer", return_value=7) as answer:
                code = cli.main(["--data", str(self.data), "--answer", "奖学金"])
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        self.assertEqual(code, 7)
        self.assertEqual(answer.call_count, 1)
        self.assertEqual(answer.call_args[0][1], "奖学金")

    def test_no_question_enters_interactive_mode(self):
        """不给问题时进入交互模式；这条分支只有真的跑一次才会被发现。"""
        with mock.patch.object(cli, "interactive") as interactive:
            code = cli.main(["--data", str(self.data)])
        self.assertEqual(code, 0)
        self.assertEqual(interactive.call_count, 1)


class EntrypointTest(unittest.TestCase):
    """回归：cli.py 曾缺少 __main__ 守卫，`python -m campus_rag.cli` 会
    静默退出（exit 0、无任何输出），这是最难发现的失败方式。"""

    def test_module_has_main_guard(self):
        source = Path(cli.__file__).read_text(encoding="utf-8")
        self.assertIn('if __name__ == "__main__":', source)

    def test_main_is_callable_and_returns_int(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.txt").write_text("奖学金", encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli.main(["--data", tmp, "奖学金", "--json"])
            self.assertIsInstance(code, int)
            self.assertEqual(code, 0)
            self.assertTrue(out.getvalue().strip())

    def test_running_as_script_exits_with_main_code(self):
        """``python -m campus_rag.cli`` 必须把 main 的返回值变成进程退出码。

        只测 ``main()`` 覆盖不到 ``raise SystemExit(main())`` 这一行——而它
        恰恰是"退出码是否传给 shell"的唯一实现。用 runpy 以 ``__main__``
        身份跑一遍，才能真正验证脚本入口。

        runpy 要求模块尚未被导入；测试文件顶部已经 import 过它，所以先
        摘掉 sys.modules 里的条目，跑完再放回去，避免污染其它测试。
        """
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.txt").write_text("奖学金", encoding="utf-8")
            saved_argv = sys.argv
            saved_module = sys.modules.pop("campus_rag.cli", None)
            sys.argv = ["campus_rag.cli", "--data", tmp, "奖学金", "--json"]
            out = io.StringIO()
            try:
                with (
                    contextlib.redirect_stdout(out),
                    self.assertRaises(SystemExit) as context,
                ):
                    runpy.run_module("campus_rag.cli", run_name="__main__")
            finally:
                sys.argv = saved_argv
                if saved_module is not None:
                    sys.modules["campus_rag.cli"] = saved_module
        self.assertEqual(context.exception.code, 0)
        self.assertTrue(out.getvalue().strip())


if __name__ == "__main__":
    unittest.main()

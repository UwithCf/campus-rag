"""多轮对话的测试。

多轮最容易出的问题是**上下文污染**：追问补全后如果被当作新问题存下来，
下一轮会在上一轮的补全结果上继续叠加，问题越滚越长、话题越漂越远。
这里把“存原话而不是补全结果”作为硬约束固定住。
"""

import tempfile
import unittest
from pathlib import Path

from campus_rag.engine import SearchEngine
from campus_rag.hybrid import HybridSearchEngine
from campus_rag.query import (
    ConversationalSearchEngine,
    is_referential,
)
from campus_rag.rag import ConversationalRAG, RAGPipeline, _accepts_history


class IsReferentialTest(unittest.TestCase):
    def test_plain_question_is_standalone(self):
        self.assertFalse(is_referential("请假三天谁批"))

    def test_question_ending_with_ne_is_followup(self):
        """中文里“……呢”是最典型的话题追问。"""
        self.assertTrue(is_referential("那一周以上呢"))
        self.assertTrue(is_referential("那助学金呢"))

    def test_referential_marker_is_detected(self):
        self.assertTrue(is_referential("这个怎么办"))

    def test_empty_is_not_referential(self):
        self.assertFalse(is_referential(""))
        self.assertFalse(is_referential("   "))

    def test_single_character_na_alone_is_not_enough(self):
        """“那个”“这些”是完整限定词，后面跟具体名词，属于正常问句。"""
        self.assertFalse(is_referential("那个教室怎么借"))

    def test_short_na_question_is_followup(self):
        """回归：“那会开除吗”曾因为只查固定词表而漏判。

        这类组合太多，穷举必然漏，所以用“以那/这开头的短句”来判断。
        """
        self.assertTrue(is_referential("那会开除吗"))
        self.assertTrue(is_referential("那怎么办"))

    def test_long_na_question_is_standalone(self):
        """带完整主语的问句不能拿去和上文拼接。"""
        self.assertFalse(is_referential("那个教室怎么借用申请"))
        self.assertFalse(is_referential("这些规定从哪年开始执行"))


class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "手册.txt").write_text(
            "学生请假三天以内由辅导员批准；三天以上一周以内由学院批准；"
            "一周以上由学生处批准。\n"
            "考试作弊的，该课程成绩记为零分，并视情节给予处分。\n"
            "国家奖学金每年8000元，申请需成绩优良。",
            encoding="utf-8",
        )
        self.engine = ConversationalSearchEngine(
            HybridSearchEngine(SearchEngine(root))
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_first_question_unchanged(self):
        self.assertEqual(self.engine.resolve("请假三天谁批"), "请假三天谁批")

    def test_followup_inherits_previous_topic(self):
        self.engine.search("请假三天谁批", top_k=2)
        resolved = self.engine.resolve("那一周以上呢")
        self.assertIn("请假", resolved)
        self.assertIn("一周以上", resolved)

    def test_standalone_question_not_modified(self):
        """换话题时不该被上一轮污染。"""
        self.engine.search("请假三天谁批", top_k=2)
        self.assertEqual(
            self.engine.resolve("宿舍能用电磁炉吗"), "宿舍能用电磁炉吗"
        )

    def test_remember_stores_original_not_resolved(self):
        """关键约束：存的必须是用户原话。

        否则下一轮会在补全结果上继续叠加，上下文越滚越长。
        """
        self.engine.search("请假三天谁批", top_k=2)
        self.engine.search("那一周以上呢", top_k=2)
        self.assertEqual(self.engine.previous_question, "那一周以上呢")

    def test_context_does_not_grow_across_rounds(self):
        for question in ("请假三天谁批", "那一周以上呢", "那病假呢", "那事假呢"):
            self.engine.search(question, top_k=2)
            self.assertLessEqual(len(self.engine.previous_question), 20)

    def test_reset_clears_context(self):
        self.engine.search("请假三天谁批", top_k=2)
        self.engine.reset()
        self.assertIsNone(self.engine.previous_question)
        self.assertEqual(self.engine.resolve("那一周以上呢"), "那一周以上呢")

    def test_last_resolved_is_exposed(self):
        self.engine.search("请假三天谁批", top_k=2)
        self.engine.search("那一周以上呢", top_k=2)
        self.assertIsNotNone(self.engine.last_resolved)

    def test_no_resolved_marker_for_standalone(self):
        self.engine.search("请假三天谁批", top_k=2)
        self.assertIsNone(self.engine.last_resolved)


class ProxyContractTest(unittest.TestCase):
    """包装层必须透传 bm25 / bm25_scores，否则置信度评估会崩。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "a.txt").write_text("国家奖学金每年8000元。", encoding="utf-8")
        base = HybridSearchEngine(SearchEngine(root))
        self.engine = ConversationalSearchEngine(base)

    def tearDown(self):
        self.tmp.cleanup()

    def test_exposes_bm25_index(self):
        self.assertIsNotNone(self.engine.bm25)
        self.assertTrue(self.engine.bm25.idf)

    def test_exposes_bm25_scores(self):
        self.assertTrue(self.engine.bm25_scores("奖学金"))

    def test_expanded_engine_also_passes_through(self):
        from campus_rag.query import ExpandedSearchEngine

        base = HybridSearchEngine(SearchEngine(Path(self.tmp.name)))
        wrapped = ExpandedSearchEngine(base)
        self.assertIsNotNone(wrapped.bm25)
        self.assertTrue(wrapped.bm25_scores("奖学金"))


class FakeLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return "答[1]"


class ConversationalRAGTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "手册.txt").write_text(
            "学生请假三天以内由辅导员批准；一周以上由学生处批准。\n"
            "国家奖学金每年8000元。",
            encoding="utf-8",
        )
        engine = ConversationalSearchEngine(
            HybridSearchEngine(SearchEngine(root))
        )
        self.llm = FakeLLM()
        self.conv = ConversationalRAG(RAGPipeline(engine, self.llm), max_turns=2)

    def tearDown(self):
        self.tmp.cleanup()

    def test_history_is_passed_to_llm(self):
        self.conv.ask("请假三天谁批", top_k=1)
        self.conv.ask("那一周以上呢", top_k=1)
        roles = [m["role"] for m in self.llm.calls[-1]]
        self.assertIn("assistant", roles)
        self.assertGreaterEqual(roles.count("user"), 2)

    def test_refused_answer_not_in_history(self):
        """拒答不该污染上下文，否则后续轮次会对着“无法确定”继续问。"""
        self.conv.ask("请假三天谁批", top_k=1)
        before = len(self.conv.history)
        answer = self.conv.ask("图书馆几点关门", top_k=1)
        self.assertTrue(answer.refused)
        self.assertEqual(len(self.conv.history), before)

    def test_history_trimmed_to_max_turns(self):
        for question in ("请假三天谁批", "奖学金多少钱", "请假三天谁批"):
            self.conv.ask(question, top_k=1)
        self.assertLessEqual(len(self.conv.history), 2)

    def test_history_size_bounded(self):
        for _ in range(6):
            self.conv.ask("请假三天谁批", top_k=1)
        self.assertLessEqual(len(self.conv.history), 2)

    def test_reset_clears_history(self):
        self.conv.ask("请假三天谁批", top_k=1)
        self.conv.reset()
        self.assertEqual(self.conv.history, [])


class MinimalPipeline:
    """不接受 history 参数的最小实现，用来验证兼容性。"""

    def answer(self, question, top_k=3):
        from campus_rag.rag import RAGAnswer

        return RAGAnswer(answer="答", sources=[])


class CompatibilityTest(unittest.TestCase):
    def test_detects_history_support(self):
        self.assertTrue(_accepts_history(RAGPipeline(None, None)))

    def test_detects_missing_history_support(self):
        self.assertFalse(_accepts_history(MinimalPipeline()))

    def test_minimal_pipeline_still_works(self):
        conv = ConversationalRAG(MinimalPipeline())
        answer = conv.ask("问题")
        self.assertEqual(answer.answer, "答")
        self.assertEqual(conv.history, [])


if __name__ == "__main__":
    unittest.main()

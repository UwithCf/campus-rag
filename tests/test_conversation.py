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
from campus_rag.rag import ConversationalRAG, RAGAnswer, RAGPipeline, _accepts_history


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
        self.engine = ConversationalSearchEngine(HybridSearchEngine(SearchEngine(root)))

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
        self.assertEqual(self.engine.resolve("宿舍能用电磁炉吗"), "宿舍能用电磁炉吗")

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

    def test_long_previous_question_is_truncated_in_context(self):
        """上一轮问题超过 40 字时，补全只带前 40 字。

        不加这道闸，用户先贴一大段通知再问"那这个呢"，检索查询会跟着
        膨胀到几百字，BM25 的分数被无关长文稀释掉。这里直接构造一个长
        上一轮问题，验证截断真的发生且长度可控。
        """
        long_question = "学校关于国家奖学金评审工作的通知" * 4  # 68 字
        self.assertGreater(len(long_question), 40)
        self.engine.remember(long_question)
        resolved = self.engine.resolve("那申请条件呢")
        self.assertTrue(resolved.startswith("那申请条件呢"))
        context = resolved[len("那申请条件呢") :].strip()
        self.assertEqual(len(context), 40)
        self.assertEqual(context, long_question[:40])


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
            "学生请假三天以内由辅导员批准；一周以上由学生处批准。\n国家奖学金每年8000元。",
            encoding="utf-8",
        )
        engine = ConversationalSearchEngine(HybridSearchEngine(SearchEngine(root)))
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
        self.assertEqual(len(self.conv.history), 2)

    def test_history_size_bounded(self):
        for _ in range(6):
            self.conv.ask("请假三天谁批", top_k=1)
        self.assertEqual(len(self.conv.history), 2)

    def test_reset_clears_history(self):
        self.conv.ask("请假三天谁批", top_k=1)
        self.conv.reset()
        self.assertEqual(self.conv.history, [])

    def test_reset_clears_engine_context(self):
        """reset 不能只清 history：检索侧的追问上文也必须清空。"""
        engine = self.conv.pipeline.engine
        self.conv.ask("请假三天谁批", top_k=1)
        self.conv.ask("那一周以上呢", top_k=1)
        self.assertIsNotNone(engine.previous_question)
        self.conv.reset()
        self.assertIsNone(engine.previous_question)
        self.assertIsNone(engine.last_resolved)
        self.assertIsNone(engine.last_query)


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

    def test_reset_without_engine_is_safe(self):
        """最小 pipeline 没有 engine/reset，reset 不能崩。"""
        conv = ConversationalRAG(MinimalPipeline())
        conv.reset()
        self.assertEqual(conv.history, [])

    def test_pipeline_without_answer_attribute_is_unsupported(self):
        """连 ``answer`` 都没有的对象不能抛异常，只能判为"不支持历史"。

        这不是假想的坏输入：Web 层允许注入任意最小契约对象，写错名字时
        应该在接线上就退化为单轮，而不是等到第一次提问才 AttributeError。
        """

        class NoAnswer:
            pass

        self.assertFalse(_accepts_history(NoAnswer()))
        self.assertFalse(_accepts_history(object()))

    def test_uninspectable_callable_is_unsupported(self):
        """``inspect.signature`` 对内置函数会抛错，必须兜住。

        ``type`` 是可调用的内置对象，但没有可读签名——``inspect.signature(type)``
        抛 ``ValueError: no signature found for builtin <class 'type'>``。
        如果这里不 catch，接一个 C 扩展实现的 pipeline 就会在构造时崩。
        """

        class BuiltinAnswer:
            answer = type  # callable，但没有 Python 层签名

        self.assertFalse(_accepts_history(BuiltinAnswer()))

    def test_var_keyword_pipeline_is_supported(self):
        """``**kwargs`` 形式的 answer 也吃 history，不能漏判。"""

        class KwargsPipeline:
            def answer(self, question, **kwargs):
                return None

        self.assertTrue(_accepts_history(KwargsPipeline()))


class HistoryLimitTest(unittest.TestCase):
    """``max_turns=0`` 表示"完全不记历史"，字数和轮数两条限制都要走对。"""

    def make_conv(self, max_turns, reply="答"):
        class EchoPipeline:
            def answer(self, question, top_k=3, history=None):
                return RAGAnswer(answer=reply, sources=[])

        return ConversationalRAG(EchoPipeline(), max_turns=max_turns)

    def test_zero_turns_never_passes_history(self):
        """``max_turns=0`` 时 ``_recent_history`` 直接返回空列表。"""
        seen = []

        class Recording:
            def answer(self, question, top_k=3, history=None):
                seen.append(list(history or []))
                return RAGAnswer(answer="答", sources=[])

        conv = ConversationalRAG(Recording(), max_turns=0)
        conv.ask("第一问")
        conv.ask("第二问")
        self.assertEqual(seen, [[], []])

    def test_zero_turns_keeps_history_list_empty(self):
        """轮数上限为 0 时，答完也不该往 history 里塞东西。

        ``_trim`` 里 ``if self.max_turns:`` 为假就跳过切片，如果这里不靠
        其它机制兜住，history 会无限增长却永远不被使用。
        """
        conv = self.make_conv(0)
        conv.ask("请假三天谁批")
        self.assertEqual(len(conv.history), 0)
        self.assertEqual(conv._recent_history(), [])

    def test_char_limit_drops_oldest_entries(self):
        """总字数超过 MAX_HISTORY_CHARS 时从最旧的开始丢。

        轮数上限放得很大，专门让字数这条限制单独生效——否则两条限制
        混在一起，字数分支永远跑不到。每轮约 10 字，上限 20：第三轮
        进来时必须丢掉最早的一轮。
        """
        conv = self.make_conv(10)
        conv.MAX_HISTORY_CHARS = 20
        conv.ask("第一问" * 3)
        conv.ask("第二问" * 3)
        conv.ask("第三问" * 3)
        self.assertLessEqual(conv._history_size(), 20)
        self.assertTrue(conv.history)
        self.assertIn("第三问", conv.history[-1][0])
        self.assertNotIn("第一问", conv.history[0][0])


if __name__ == "__main__":
    unittest.main()

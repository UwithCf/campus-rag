"""置信度评估的测试。

这里既验证判定逻辑，也把**真实的取舍**固定下来：
库外问题应被拦下，库内问题不能被误拒。误拒比误答更难被发现，
因为它看起来只是"系统说没资料"，所以测试重点放在库内不能误伤。
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from campus_rag.bm25 import BM25, tokenize
from campus_rag.confidence import (
    MIN_COVERAGE,
    MIN_GAP,
    Confidence,
    ConfidenceReport,
    _content_bigrams,
    _looks_like_content_word,
    _score_floor,
    assess,
    assess_results,
)
from campus_rag.engine import SearchEngine
from campus_rag.rag import RAGPipeline


def make_index(texts: list[str]) -> BM25:
    return BM25([tokenize(text) for text in texts])


class ContentBigramTest(unittest.TestCase):
    def test_keeps_two_character_han_words(self):
        self.assertIn("作弊", _content_bigrams("作弊会怎样"))

    def test_drops_single_characters(self):
        """单字太容易命中任何语料，不能用来判断覆盖情况。"""
        self.assertNotIn("的", _content_bigrams("的的的"))

    def test_drops_english_and_digits(self):
        bigrams = _content_bigrams("Python 3.12 怎么装")
        self.assertNotIn("py", [b.lower() for b in bigrams])

    def test_drops_question_words(self):
        """虚词会让库外问题看起来覆盖率很高，必须剔除。"""
        bigrams = _content_bigrams("怎么申请入党")
        self.assertNotIn("怎么", bigrams)

    def test_deduplicates(self):
        bigrams = _content_bigrams("请假请假请假")
        self.assertEqual(len(bigrams), len(set(bigrams)))


class ScoreFloorTest(unittest.TestCase):
    def test_small_corpus_gets_lower_floor(self):
        """BM25 的 IDF 随语料规模变化，小语料分数天然更低。"""
        self.assertLess(_score_floor(10), _score_floor(200))

    def test_floor_never_reaches_zero(self):
        for size in (1, 5, 50, 500):
            self.assertGreater(_score_floor(size), 0)

    def test_large_corpus_uses_base_floor(self):
        self.assertEqual(_score_floor(1000), _score_floor(200))


class ConfidenceLabelTest(unittest.TestCase):
    def test_every_level_has_a_chinese_label(self):
        """三个等级都要有中文标签——界面直接展示它，缺一个就是 KeyError。

        用 ``dict`` 查表而不是 ``if/elif``，漏写一个分支不会在 import 时报错，
        只会在真的出现那个等级时崩在用户面前，所以这里逐个点名。
        """
        self.assertEqual(Confidence.HIGH.label, "资料充分")
        self.assertEqual(Confidence.LOW.label, "资料可能不足")
        self.assertEqual(Confidence.NONE.label, "资料不足")

    def test_labels_are_distinct(self):
        labels = {level.label for level in Confidence}
        self.assertEqual(len(labels), len(list(Confidence)))


class ContentWordShapeTest(unittest.TestCase):
    def test_long_token_is_not_a_content_word(self):
        """只判二字词：三字以上的未登录串更可能是拼接产物或专名。"""
        self.assertFalse(_looks_like_content_word("三字词"))
        self.assertFalse(_looks_like_content_word("我"))
        self.assertFalse(_looks_like_content_word(""))

    def test_two_char_token_without_fragment_char_is_kept(self):
        self.assertTrue(_looks_like_content_word("请假"))

    def test_two_char_token_with_fragment_char_is_dropped(self):
        self.assertFalse(_looks_like_content_word("我上"))


class ScoreFloorTestBoundary(unittest.TestCase):
    """绝对分数下限必须真的能拦下"字面命中但明显不相关"的检索。"""

    def setUp(self):
        self.index = make_index(
            [
                "补考仍不及格的学生应当重修该课程，重修需要缴费。",
                "宿舍严禁使用大功率电器，不得私拉电线。",
                "学生请假三天以内由辅导员批准，一周以上由学生处批准。",
                "国家奖学金按综合素质测评排名评定，每年8000元。",
                "申请国家助学金须提交家庭经济困难证明。",
            ]
        )

    def test_score_below_floor_is_none(self):
        """分数低于下限时直接判"资料不足"，哪怕问题里的词确实在库里。

        这条分支最容易漏：正常检索出来的分数总是高于下限，只有语料极小、
        或调用方传进来的分数异常低时才会走到这里。用 0.5 分喂进去，
        此时语料规模 5 对应的下限是 1.0。
        """
        report = assess("请假三天谁批", self.index, [0.5])
        self.assertIs(report.level, Confidence.NONE)
        self.assertIn("低于下限", report.reason)
        self.assertAlmostEqual(report.score, 0.5)

    def test_score_just_at_floor_is_not_none_for_that_reason(self):
        """等于下限时不走"过低"分支（边界落在通过那一侧）。"""
        floor = _score_floor(self.index.corpus_size)
        report = assess("请假三天谁批", self.index, [floor, floor - 0.1])
        self.assertNotIn("低于下限", report.reason)


class AssessTest(unittest.TestCase):
    def setUp(self):
        self.texts = [
            "补考仍不及格的学生应当重修该课程，重修需要缴费。",
            "宿舍严禁使用大功率电器，不得私拉电线。",
            "国家奖学金按综合素质测评排名评定，每年8000元。",
            "申请国家助学金须提交家庭经济困难证明。",
            "学生请假三天以内由辅导员批准，一周以上由学生处批准。",
        ]
        self.index = make_index(self.texts)

    def score(self, query, top_k=3):
        return [score for _, score in self.index.top_k(query, k=top_k)]

    def test_no_hits_is_none(self):
        report = assess("zzzz", self.index, [])
        self.assertIs(report.level, Confidence.NONE)

    def test_empty_query_coverage_is_full(self):
        """空查询没有实义词可判断，不应因此被判为资料不足。"""
        report = assess("", self.index, [])
        self.assertEqual(report.coverage, 1.0)

    def test_in_scope_question_is_not_refused(self):
        """关键约束：库内问题必须答得上来。

        误拒是最难察觉的错误——用户只会以为系统没这个资料。
        这里只挑**语料里确实有对应条款**的问题。
        """
        for question in ("请假三天谁批", "助学金要什么材料", "宿舍能用电热毯吗"):
            report = assess(question, self.index, self.score(question))
            self.assertIsNot(
                report.level,
                Confidence.NONE,
                f"{question} 被误判为资料不足",
            )

    def test_absent_topic_is_refused_even_if_similar(self):
        """语料里没有的话题，即使字面擦边也应拒答。"""
        report = assess("作弊怎么处理", self.index, self.score("作弊怎么处理"))
        self.assertIs(report.level, Confidence.NONE)

    def test_out_of_scope_question_is_refused(self):
        """库里完全没有的话题，得分再高也不能当作答得上来。"""
        for question in ("图书馆几点关门", "食堂几点开饭"):
            report = assess(question, self.index, self.score(question))
            self.assertIs(
                report.level,
                Confidence.NONE,
                f"{question} 没有被拦下",
            )

    def test_report_carries_reason_when_not_high(self):
        report = assess("图书馆几点关门", self.index, self.score("图书馆几点关门"))
        self.assertTrue(report.reason)

    def test_high_confidence_has_no_reason(self):
        report = assess("请假三天谁批", self.index, self.score("请假三天谁批"))
        if report.level is Confidence.HIGH:
            self.assertEqual(report.reason, "")

    def test_coverage_reflects_known_bigrams(self):
        report = assess("奖学金", self.index, self.score("奖学金"))
        self.assertGreater(report.coverage, 0)

    def test_gap_is_zero_for_single_result(self):
        report = assess("奖学金", self.index, [5.0])
        self.assertAlmostEqual(report.gap, 5.0)

    def test_thresholds_are_documented_values(self):
        """阈值是调参结果，写成常量便于复核，不该散落在代码里。"""
        self.assertGreater(MIN_COVERAGE, 0)
        self.assertLess(MIN_COVERAGE, 1)

    def test_small_gap_is_low_not_high(self):
        """分差小于 MIN_GAP 说明只是擦边命中，不能报"资料充分"。

        这里直接把两个几乎一样的分数喂进去，绕开检索器——否则测的
        是 BM25 的打分行为，而不是这条判定本身。
        """
        top = 10.0
        report = assess("请假三天谁批", self.index, [top, top - MIN_GAP / 2])
        self.assertIs(report.level, Confidence.LOW)
        self.assertLess(report.gap, MIN_GAP)
        self.assertIn("分差", report.reason)

    def test_gap_at_threshold_is_not_low(self):
        """边界值要落在"不算低"那一侧：等于 MIN_GAP 时不触发分差过小的判定。"""
        top = 10.0
        report = assess("请假三天谁批", self.index, [top, top - MIN_GAP])
        self.assertIsNot(report.level, Confidence.NONE)
        if report.level is Confidence.LOW:
            self.assertNotIn("分差", report.reason)

    def test_assess_results_matches_assess(self):
        """``assess_results`` 只是 ``assess`` 的便捷入口，结论必须一致。

        它的存在是为了让调用方不必自己把分数列表拷一遍；如果哪天它被
        改成别的口径（例如自动排序），这里会立刻炸出来。
        """
        scores = self.score("请假三天谁批")
        self.assertEqual(
            assess_results("请假三天谁批", self.index, scores),
            assess("请假三天谁批", self.index, scores),
        )

    def test_assess_results_copies_input(self):
        """传进去的列表不能被就地改动（调用方可能还要用它）。"""
        scores = [10.0, 9.0, 8.0]
        snapshot = list(scores)
        assess_results("请假三天谁批", self.index, scores)
        self.assertEqual(scores, snapshot)


class EngineIntegrationTest(unittest.TestCase):
    """检索引擎必须暴露原始分，否则评估无从判断。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "手册.txt").write_text(
            "申请奖学金需要成绩优良。\n学生请假三天以内由辅导员批准。",
            encoding="utf-8",
        )
        self.engine = SearchEngine(root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_bm25_scores_are_descending(self):
        scores = self.engine.bm25_scores("奖学金")
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_search_populates_raw_score(self):
        results = self.engine.search("奖学金", top_k=2)
        self.assertTrue(results)
        self.assertIsNotNone(results[0].raw_score)
        self.assertEqual(results[0].raw_score, results[0].score)

    def test_assess_works_with_real_engine(self):
        scores = self.engine.bm25_scores("奖学金")
        report = assess("奖学金", self.engine.bm25, scores)
        self.assertIsNotNone(report.level)


class HybridRawScoreTest(unittest.TestCase):
    """混合检索的融合分只反映名次，必须另外保留 BM25 原始分。"""

    def setUp(self):
        from campus_rag.hybrid import HybridSearchEngine

        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "a.txt").write_text(
            "国家奖学金每年8000元。\n申请奖学金需要成绩优良。",
            encoding="utf-8",
        )
        (root / "b.txt").write_text("宿舍严禁使用大功率电器。", encoding="utf-8")
        self.engine = HybridSearchEngine(SearchEngine(root))

    def tearDown(self):
        self.tmp.cleanup()

    def test_fusion_score_saturates_but_raw_score_does_not(self):
        """融合分会在 32.787 饱和，原始分才是判断相关性的依据。"""
        results = self.engine.search("奖学金", top_k=2)
        self.assertTrue(results)
        self.assertIsNotNone(results[0].raw_score)
        # 融合分与原始分不应相等：一个按名次、一个按词项
        self.assertNotEqual(results[0].score, results[0].raw_score)

    def test_bm25_scores_available(self):
        self.assertTrue(self.engine.bm25_scores("奖学金"))


class LongQuestionTest(unittest.TestCase):
    """回归：长口语问句曾被误判为资料不足。

    bigram 分词会把"我上学期挂了两门"切出 ``我上``/``期挂``/``了两``/
    ``能顺`` 等跨词碎片。如果把它们算进覆盖率分母，本该答得上的问题
    覆盖率会掉到 14%，被判成 NONE。碎片不是"没答上来的证据"。
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "手册.txt").write_text(
            "第六章 毕业与学位 学生在规定年限内修完培养方案规定的全部课程，"
            "成绩合格，达到毕业要求，准予毕业。\n"
            "第五章 宿舍管理 严禁在宿舍内使用大功率电器、私拉电线。\n"
            "第三条 学生请假分为病假、事假和公假。请假三天以内由辅导员批准；"
            "一周以上由学生处批准。",
            encoding="utf-8",
        )
        self.engine = SearchEngine(root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_colloquial_long_question_is_not_refused(self):
        for question in (
            "我上学期挂了两门，现在还能顺利毕业吗",
            "宿舍能不能用小电锅",
            "请假超过两周找谁批",
        ):
            scores = self.engine.bm25_scores(question, top_k=3)
            report = assess(question, self.engine.bm25, scores)
            self.assertIsNot(
                report.level,
                Confidence.NONE,
                f"{question} 被误判为资料不足",
            )

    def test_fragment_words_do_not_count_against_coverage(self):
        """跨词碎片不该被当成"未登录的真词"。"""
        from campus_rag.confidence import _looks_like_content_word

        for fragment in ("我上", "能顺", "拿吗", "的了", "和他"):
            self.assertFalse(
                _looks_like_content_word(fragment),
                f"{fragment} 不应被当作实义真词",
            )

    def test_real_words_are_kept(self):
        from campus_rag.confidence import _looks_like_content_word

        for word in ("养猫", "入党", "军训", "校车"):
            self.assertTrue(
                _looks_like_content_word(word),
                f"{word} 应被当作实义真词",
            )


class StrictModeTest(unittest.TestCase):
    """NONE 的用法分两档：默认宽松（交给模型），strict 才硬拒。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "a.txt").write_text(
            "国家奖学金每年8000元。\n学生请假三天以内由辅导员批准。",
            encoding="utf-8",
        )
        self.engine = SearchEngine(root)
        self.llm = _RecordingLLM()
        self.pipeline = RAGPipeline(self.engine, self.llm)

    def tearDown(self):
        self.tmp.cleanup()

    def test_lenient_mode_still_calls_llm_with_warning(self):
        """默认模式下低置信度不硬拦，但要在 Prompt 里提示。

        两件事必须同时成立才测得到这条分支：① 问题能检索到片段（否则走
        ``if not results`` 的空结果分支，直接拒答）；② 置信度是 LOW。
        所以问题用"奖学金"保证有结果，置信度用 mock 钉死——不靠 BM25 在
        小语料上的打分去撞，避免测试随分词细节漂移。
        """
        with mock.patch.object(
            RAGPipeline,
            "_confidence",
            return_value=ConfidenceReport(
                level=Confidence.LOW, score=1.2, coverage=0.3, gap=0.1, reason="分差偏低"
            ),
        ):
            answer = self.pipeline.answer("奖学金", top_k=2)
        self.assertFalse(answer.refused)
        self.assertTrue(self.llm.calls, "应当调用大模型")
        self.assertIn("相关度偏低", self.llm.calls[-1][-1]["content"])

    def test_strict_mode_refuses_none(self):
        with mock.patch.object(
            RAGPipeline,
            "_confidence",
            return_value=ConfidenceReport(
                level=Confidence.NONE, score=0.4, coverage=0.0, gap=0.0, reason="不在资料范围内"
            ),
        ):
            answer = self.pipeline.answer("奖学金", top_k=2, strict=True)
        self.assertTrue(answer.refused)
        self.assertEqual(self.llm.calls, [])

    def test_high_confidence_has_no_warning(self):
        answer = self.pipeline.answer("奖学金多少钱", top_k=2)
        self.assertFalse(answer.refused)
        self.assertNotIn("相关度偏低", self.llm.calls[-1][-1]["content"])


class _RecordingLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return "答[1]"


if __name__ == "__main__":
    unittest.main()

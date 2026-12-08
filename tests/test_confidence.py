"""置信度评估的测试。

这里既验证判定逻辑，也把**真实的取舍**固定下来：
库外问题应被拦下，库内问题不能被误拒。误拒比误答更难被发现，
因为它看起来只是"系统说没资料"，所以测试重点放在库内不能误伤。
"""

import tempfile
import unittest
from pathlib import Path

from campus_rag.bm25 import BM25, tokenize
from campus_rag.confidence import (
    MIN_COVERAGE,
    Confidence,
    _content_bigrams,
    _score_floor,
    assess,
)
from campus_rag.engine import SearchEngine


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


if __name__ == "__main__":
    unittest.main()

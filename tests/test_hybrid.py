import tempfile
import unittest
from pathlib import Path

from campus_rag.engine import SearchEngine
from campus_rag.hybrid import HybridConfig, HybridSearchEngine, rrf_fuse
from campus_rag.semantic import LSAConfig, LSAIndex


class RRFFusionTest(unittest.TestCase):
    def test_single_ranking_keeps_order(self):
        fused = rrf_fuse([[2, 0, 1]], k=60)
        self.assertEqual([index for index, _ in fused], [2, 0, 1])

    def test_document_in_both_rankings_wins(self):
        fused = rrf_fuse([[0, 1, 2], [0, 2, 1]], k=60)
        self.assertEqual(fused[0][0], 0)
        self.assertGreater(fused[0][1], fused[1][1])

    def test_weights_shift_ranking(self):
        fused = rrf_fuse([[0, 1], [1, 0]], weights=[3.0, 0.5], k=60)
        self.assertEqual(fused[0][0], 0)

    def test_weights_length_must_match(self):
        with self.assertRaises(ValueError):
            rrf_fuse([[0]], weights=[1.0, 1.0])

    def test_k_must_be_positive(self):
        with self.assertRaises(ValueError):
            rrf_fuse([[0]], k=0)


class LSATest(unittest.TestCase):
    def setUp(self):
        self.documents = [
            "补考仍不及格的学生应当重修该课程，重修需要缴费。",
            "宿舍严禁使用大功率电器，不得私拉电线。",
            "国家奖学金按综合素质测评排名评定，每年8000元。",
            "申请国家助学金须提交家庭经济困难证明。",
        ]
        self.index = LSAIndex(
            self.documents,
            LSAConfig(dimensions=3, iterations=20, seed=7),
        )

    def test_scores_cover_every_document(self):
        self.assertEqual(len(self.index.scores("奖学金")), len(self.documents))

    def test_scholarship_query_ranks_relevant_document(self):
        ranked = self.index.search("奖学金", top_k=2)
        self.assertTrue(ranked)
        self.assertEqual(ranked[0][0], 2)

    def test_search_respects_top_k(self):
        self.assertLessEqual(len(self.index.search("学生", top_k=1)), 1)

    def test_empty_query_has_no_scores(self):
        self.assertEqual(self.index.scores(""), [0.0] * len(self.documents))

    def test_embedding_norms_are_precomputed(self):
        self.assertEqual(len(self.index.embedding_norms), len(self.documents))
        self.assertGreater(max(self.index.embedding_norms), 0)

    def test_tiny_corpus_does_not_crash(self):
        index = LSAIndex(["只有一句话。"])
        self.assertEqual(index.scores("一句话"), [0.0])
        self.assertEqual(index.embedding_norms, [0.0])


class HybridEngineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "教务.txt").write_text(
            "补考仍不及格的学生应当重修该课程。", encoding="utf-8"
        )
        (root / "宿舍.txt").write_text(
            "宿舍严禁使用大功率电器，不得私拉电线。", encoding="utf-8"
        )
        (root / "奖助.txt").write_text(
            "国家奖学金每年8000元，助学金需要家庭经济困难证明。",
            encoding="utf-8",
        )
        self.engine = HybridSearchEngine(SearchEngine(root))

    def tearDown(self):
        self.tmp.cleanup()

    def test_mode_and_documents(self):
        self.assertEqual(self.engine.mode, "hybrid")
        self.assertEqual(len(self.engine.documents), 3)

    def test_search_returns_scored_results(self):
        results = self.engine.search("奖学金", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].source, "奖助.txt")
        self.assertGreater(results[0].score, 0)
        self.assertGreaterEqual(results[0].score, results[1].score)

    def test_respects_top_k(self):
        self.assertEqual(len(self.engine.search("学生", top_k=1)), 1)
        self.assertEqual(self.engine.search("学生", top_k=0), [])

    def test_empty_query_returns_nothing(self):
        self.assertEqual(self.engine.search("", top_k=3), [])

    def test_custom_config_is_used(self):
        engine = HybridSearchEngine(
            self.engine.base,
            config=HybridConfig(rrf_k=10, bm25_weight=2.0, lsa_weight=1.0),
        )
        results = engine.search("补考", top_k=1)
        self.assertTrue(results)
        self.assertEqual(results[0].source, "教务.txt")


if __name__ == "__main__":
    unittest.main()

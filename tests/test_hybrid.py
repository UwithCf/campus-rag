import tempfile
import unittest
from pathlib import Path
from unittest import mock

from campus_rag import semantic as semantic_module
from campus_rag.bm25 import tokenize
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


class LSADeterminismTest(unittest.TestCase):
    """词项顺序决定 position 映射，从而决定随机投影落在哪一维。

    回归：terms 曾直接取自 Counter 的迭代顺序，受 PYTHONHASHSEED 影响，
    同一个 seed 在不同进程里会训练出不同的语义空间，检索排序不可复现。
    """

    DOCUMENTS = [
        "补考仍不及格的学生应当重修该课程，重修需要缴费。",
        "宿舍严禁使用大功率电器，不得私拉电线。",
        "国家奖学金按综合素质测评排名评定，每年8000元。",
        "申请国家助学金须提交家庭经济困难证明。",
    ]

    def test_term_order_follows_document_frequency_not_hash_order(self):
        index = LSAIndex(self.DOCUMENTS, LSAConfig(dimensions=3, iterations=20, seed=7))

        # 独立复算 (-df, term) 排序键：df 高的词靠前，同频按字典序
        doc_freq = {}
        for document in self.DOCUMENTS:
            for term in set(tokenize(document)):
                doc_freq[term] = doc_freq.get(term, 0) + 1
        expected = sorted(doc_freq, key=lambda term: (-doc_freq[term], term))

        self.assertEqual(list(index.position), expected)
        # 同一 df 的连续词项内部必须是字典序，而不是 Counter 的哈希顺序
        by_freq = {}
        for term in index.position:
            by_freq.setdefault(doc_freq[term], []).append(term)
        for terms in by_freq.values():
            self.assertEqual(terms, sorted(terms))

    def test_repeated_builds_are_identical(self):
        first = LSAIndex(self.DOCUMENTS, LSAConfig(dimensions=3, iterations=20, seed=7))
        second = LSAIndex(self.DOCUMENTS, LSAConfig(dimensions=3, iterations=20, seed=7))
        self.assertEqual(list(first.position), list(second.position))
        self.assertEqual(first.scores("奖学金"), second.scores("奖学金"))
        self.assertEqual(first.embeddings, second.embeddings)


class HybridEngineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "教务.txt").write_text("补考仍不及格的学生应当重修该课程。", encoding="utf-8")
        (root / "宿舍.txt").write_text("宿舍严禁使用大功率电器，不得私拉电线。", encoding="utf-8")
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


class LSABranchTest(unittest.TestCase):
    """覆盖 semantic.py 中的防御性分支与边界路径。

    这些分支在正常语料上几乎不会被走到（退化的 SVD、缓存写不进去、
    投影恰好为零……），但一旦走进来就可能抛异常，所以逐个精确触发。
    """

    DOCUMENTS = [
        "补考仍不及格的学生应当重修该课程，重修需要缴费。",
        "宿舍严禁使用大功率电器，不得私拉电线。",
        "国家奖学金按综合素质测评排名评定，每年8000元。",
        "申请国家助学金须提交家庭经济困难证明。",
    ]

    def _documents(self):
        return list(self.DOCUMENTS)

    def _config(self, **overrides):
        params = {"dimensions": 3, "iterations": 20, "seed": 7}
        params.update(overrides)
        return LSAConfig(**params)

    def test_orthogonalize_keeps_vector_when_dot_product_is_zero(self):
        """semantic.py:48->46：点积为 0 时不能做减法，向量要原样返回。

        传一个与基向量正交的向量，`if dot:` 为假，直接跳过减法分支。
        """
        result = semantic_module._orthogonalize([1.0, 0.0], [[0.0, 1.0]])
        self.assertEqual(result, [1.0, 0.0])

    def test_build_survives_cache_write_failure(self):
        """semantic.py:138-139：缓存写不进去时 `except OSError: pass`。

        把 cache_dir 指到一个已存在的**普通文件**上：`mkdir` 抛
        FileExistsError（OSError 子类），读缓存同样失败，但索引必须照常建好。
        """
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "cache-is-a-file"
            blocker.write_text("占用这个路径，让 mkdir 必定失败", encoding="utf-8")
            index = LSAIndex(self._documents(), self._config(), cache_dir=blocker)

            self.assertFalse(index.from_cache)
            self.assertEqual(len(index.scores("奖学金")), len(self.DOCUMENTS))

    def test_empty_text_list_returns_early(self):
        """semantic.py:144：`tokenized` 为空时 `_build` 直接返回。

        空文本列表下不能有 position/embeddings，查询也不能崩。
        """
        index = LSAIndex([])

        self.assertEqual(index.basis, [])
        self.assertEqual(index.position, {})
        self.assertEqual(index.scores("任何"), [])
        self.assertEqual(index.search("任何"), [])

    def test_max_features_truncates_vocabulary(self):
        """semantic.py:158：词项数超过 max_features 时要截断。

        max_features=1 只剩一个词项，`len(self.position) < 2` 随即触发
        退化分支（不训练语义空间），这是预期行为，断言按实际结果写。
        """
        documents = self._documents()
        index = LSAIndex(documents, self._config(max_features=1))

        self.assertEqual(len(index.position), 1)
        self.assertEqual(len(index.idf), 1)
        self.assertEqual(index.basis, [])
        self.assertEqual(index.embeddings, [[] for _ in documents])
        self.assertEqual(index.embedding_norms, [0.0 for _ in documents])
        self.assertEqual(index.scores("补考"), [0.0 for _ in documents])

    def test_zero_norm_after_orthogonalize_skips_dimension(self):
        """semantic.py:196：正交化后范数为 0 的维度要被跳过。

        正常语料里随机高斯向量几乎不可能正交到零，所以给 `_orthogonalize`
        打桩：只在**第一次调用**（第一维求完初始向量后）返回零向量，
        其余调用回落到真实实现，触发 `norm < _EPSILON` 的 `continue`。
        """
        real_orthogonalize = semantic_module._orthogonalize
        calls = {"count": 0}

        def fake_orthogonalize(vector, basis):
            calls["count"] += 1
            if calls["count"] == 1:
                return [0.0] * len(vector)
            return real_orthogonalize(vector, basis)

        with mock.patch.object(semantic_module, "_orthogonalize", fake_orthogonalize):
            index = LSAIndex(self._documents(), self._config())

        self.assertEqual(calls["count"] >= 2, True)  # 桩确实被调用
        # 第一维被跳过，其余维度照常收敛，所以基向量比请求维度少一个
        self.assertEqual(len(index.basis), 2)
        self.assertEqual(len(index.embedding_norms), len(self.DOCUMENTS))
        self.assertGreater(max(index.embedding_norms), 0)

    def test_zero_projection_document_is_skipped(self):
        """semantic.py:209：某篇文档在投影上为 0 时 `if not value: continue`。

        让 `_normalize` 对第一篇文档返回空字典，它的 items() 为空、
        projected 自然是 0.0，正好走到这一条防御分支。
        """
        real_normalize = semantic_module._normalize
        calls = {"count": 0}

        def fake_normalize(vector):
            calls["count"] += 1
            if calls["count"] == 1:
                return {}
            return real_normalize(vector)

        with mock.patch.object(semantic_module, "_normalize", fake_normalize):
            index = LSAIndex(self._documents(), self._config())

        self.assertEqual(len(index.embedding_norms), len(self.DOCUMENTS))
        # 第一篇文档的向量被清空，其余文档仍应得到非零向量
        self.assertEqual(index.embedding_norms[0], 0.0)
        self.assertGreater(max(index.embedding_norms[1:]), 0)

    def test_zero_norm_in_iteration_breaks_loop(self):
        """semantic.py:216：内层幂迭代里范数为 0 要 break。

        同样打桩 `_orthogonalize`，但让**第二次调用**（第一次内层迭代）
        返回零向量，触发 break 跳出迭代而不是继续归一化除零。
        """
        real_orthogonalize = semantic_module._orthogonalize
        calls = {"count": 0}

        def fake_orthogonalize(vector, basis):
            calls["count"] += 1
            if calls["count"] == 2:
                return [0.0] * len(vector)
            return real_orthogonalize(vector, basis)

        with mock.patch.object(semantic_module, "_orthogonalize", fake_orthogonalize):
            index = LSAIndex(self._documents(), self._config())

        self.assertEqual(calls["count"] > 2, True)  # break 之后后续维度仍在跑
        self.assertEqual(len(index.basis), 3)
        self.assertEqual(len(index.embedding_norms), len(self.DOCUMENTS))

    def test_zero_projected_vector_is_dropped_from_basis(self):
        """semantic.py:224：收敛后投影为零的维度不进入 basis。

        `projected` 的长度恒等于文档数，而内层 `updated` 的长度是词项数，
        `embedding_norms` 的长度是 basis 维度数，三者互不相等；据此让
        `_norm` 只对"长度等于文档数"的入参返回 0.0，精确打掉这一条 `continue`，
        结果就是 basis 为空、查询全部得 0 分。
        """
        real_norm = semantic_module._norm
        document_count = len(self.DOCUMENTS)

        def fake_norm(vector):
            if len(vector) == document_count:
                return 0.0
            return real_norm(vector)

        with mock.patch.object(semantic_module, "_norm", fake_norm):
            index = LSAIndex(self._documents(), self._config())

        self.assertEqual(index.basis, [])
        self.assertEqual(index.scores("奖学金"), [0.0 for _ in self.DOCUMENTS])

    def test_zero_query_vector_scores_all_zero(self):
        """semantic.py:269：查询向量范数为 0 时直接返回全 0，不做除法。

        `_query_vector` 被替换成零向量：长度非 0 所以过得了前面的 `not` 判断，
        但 `_norm` 为 0，必须走这条兜底分支而不是除零。
        """
        index = LSAIndex(self._documents(), self._config())
        self.assertTrue(index.basis)

        with mock.patch.object(
            semantic_module.LSAIndex,
            "_query_vector",
            return_value=[0.0] * len(index.basis),
        ):
            scores = index.scores("奖学金")

        self.assertEqual(scores, [0.0 for _ in self.DOCUMENTS])

    def test_cached_index_handles_empty_embedding(self):
        """semantic.py:274-275：命中缓存后仍要防住空向量 / 零范数。

        先建一次带 cache_dir 的索引，再建第二个同参数同文本的索引命中缓存，
        然后人为清空第 0 条的向量，验证它被判 0 分且不影响其它条目。
        """
        documents = self._documents()
        config = self._config()
        with tempfile.TemporaryDirectory() as tmp:
            first = LSAIndex(documents, config, cache_dir=tmp)
            self.assertFalse(first.from_cache)

            second = LSAIndex(documents, config, cache_dir=tmp)
            self.assertTrue(second.from_cache)

            before = second.scores("奖学金")
            second.embeddings[0] = []
            second.embedding_norms[0] = 0.0
            after = second.scores("奖学金")

        self.assertEqual(len(after), len(documents))
        self.assertEqual(after[0], 0.0)
        # 其余条目不受影响，仍与清空前的分数一致
        self.assertEqual(after[1:], before[1:])

    def test_search_returns_nothing_for_non_positive_top_k(self):
        """semantic.py:285：top_k <= 0 时直接返回空列表。"""
        index = LSAIndex(self._documents(), self._config())

        self.assertEqual(index.search("奖学金", top_k=0), [])
        self.assertEqual(index.search("奖学金", top_k=-1), [])


if __name__ == "__main__":
    unittest.main()

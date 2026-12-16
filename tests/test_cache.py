"""LSA 索引缓存的测试。

缓存最容易出两类事故：读到过期索引导致检索结果悄悄变化，以及缓存文件
损坏导致整个服务起不来。两类都在这里覆盖。
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from campus_rag.engine import SearchEngine
from campus_rag.hybrid import HybridSearchEngine
from campus_rag.semantic import LSAConfig, LSAIndex


class CacheHitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = Path(self.tmp.name) / "cache"
        self.docs = Path(self.tmp.name) / "docs"
        self.docs.mkdir()
        (self.docs / "手册.txt").write_text(
            "国家奖学金每年8000元。\n申请国家助学金须提交家庭经济困难证明。\n"
            "学生请假三天以内由辅导员批准。",
            encoding="utf-8",
        )

    def tearDown(self):
        shutil.rmtree(self.tmp.name, ignore_errors=True)

    def build(self, cache_dir=None, config=None):
        return HybridSearchEngine(
            SearchEngine(self.docs),
            lsa_config=config,
            cache_dir=cache_dir,
        )

    def test_second_build_uses_cache(self):
        first = self.build(self.cache)
        self.assertFalse(first.lsa.from_cache)
        second = self.build(self.cache)
        self.assertTrue(second.lsa.from_cache)

    def test_cached_results_are_identical(self):
        """缓存必须与重新计算完全等价，否则检索结果会悄悄变化。"""
        cold = self.build(self.cache)
        warm = self.build(self.cache)
        for query, k in (("奖学金", 3), ("请假", 2), ("助学金", 3)):
            cold_results = [(r.text, r.score) for r in cold.search(query, top_k=k)]
            warm_results = [(r.text, r.score) for r in warm.search(query, top_k=k)]
            self.assertEqual(cold_results, warm_results, f"{query} 结果不一致")

    def test_no_cache_dir_still_works(self):
        engine = self.build(None)
        self.assertFalse(engine.lsa.from_cache)
        self.assertTrue(engine.search("奖学金", top_k=2))


class CacheInvalidationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = Path(self.tmp.name) / "cache"
        self.docs = Path(self.tmp.name) / "docs"
        self.docs.mkdir()
        (self.docs / "a.txt").write_text("国家奖学金每年8000元。", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp.name, ignore_errors=True)

    def build(self, config=None):
        return HybridSearchEngine(
            SearchEngine(self.docs),
            lsa_config=config,
            cache_dir=self.cache,
        )

    def test_config_change_invalidates(self):
        self.build()
        changed = self.build(LSAConfig(dimensions=8))
        self.assertFalse(changed.lsa.from_cache)

    def test_same_config_reuses(self):
        self.build(LSAConfig(dimensions=8))
        again = self.build(LSAConfig(dimensions=8))
        self.assertTrue(again.lsa.from_cache)

    def test_seed_change_invalidates(self):
        """seed 决定随机投影，换了必须重建，否则结果对不上配置。"""
        self.build()
        changed = self.build(LSAConfig(seed=12345))
        self.assertFalse(changed.lsa.from_cache)

    def test_content_change_invalidates(self):
        self.build()
        (self.docs / "b.txt").write_text("宿舍严禁使用大功率电器。", encoding="utf-8")
        changed = self.build()
        self.assertFalse(changed.lsa.from_cache)

    def test_corrupted_cache_is_ignored(self):
        self.build()
        for path in self.cache.glob("lsa-*.json"):
            path.write_text("{ not valid json", encoding="utf-8")
        engine = self.build()
        self.assertFalse(engine.lsa.from_cache)
        self.assertTrue(engine.search("奖学金", top_k=1))

    def test_partial_cache_is_ignored(self):
        self.build()
        for path in self.cache.glob("lsa-*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            del payload["embeddings"]
            path.write_text(json.dumps(payload), encoding="utf-8")
        engine = self.build()
        self.assertFalse(engine.lsa.from_cache)

    def test_mismatched_chunk_count_is_ignored(self):
        """缓存里的片段数和当前语料对不上时必须重建。

        用多片段语料：单片段时“截断”等于没截断，测不出问题。
        """
        (self.docs / "c.txt").write_text(
            "宿舍严禁使用大功率电器。\n学生请假三天以内由辅导员批准。",
            encoding="utf-8",
        )
        self.build()
        for path in self.cache.glob("lsa-*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertGreater(len(payload["embeddings"]), 1)
            payload["embeddings"] = payload["embeddings"][:1]
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        engine = self.build()
        self.assertFalse(engine.lsa.from_cache)


class CacheRobustnessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.docs = Path(self.tmp.name) / "docs"
        self.docs.mkdir()
        (self.docs / "a.txt").write_text("国家奖学金每年8000元。", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp.name, ignore_errors=True)

    def test_unwritable_cache_dir_does_not_break_search(self):
        """写不了缓存只是慢一点，不能影响检索本身。"""
        # 用普通文件占住缓存目录的父路径：mkdir 会真的触发 OSError，
        # 而不是像不存在的多级目录那样被成功创建。
        blocker = Path(self.tmp.name) / "blocked"
        blocker.write_text("not a directory", encoding="utf-8")
        engine = HybridSearchEngine(
            SearchEngine(self.docs),
            cache_dir=blocker / "child",
        )
        self.assertTrue(engine.search("奖学金", top_k=1))

    def test_cache_dir_creates_missing_parents(self):
        """正常情况：多级缓存目录会被自动创建并写入缓存文件。"""
        cache = Path(self.tmp.name) / "absent" / "deep" / "path"
        engine = HybridSearchEngine(SearchEngine(self.docs), cache_dir=cache)
        self.assertTrue(engine.search("奖学金", top_k=1))
        self.assertTrue(cache.is_dir())
        self.assertEqual(len(list(cache.glob("lsa-*.json"))), 1)
        self.assertEqual(list(cache.glob("*.tmp")), [])

    def test_index_without_cache_has_no_files(self):
        index = LSAIndex(["奖学金每年8000元。", "助学金需要困难证明。"])
        self.assertFalse(index.from_cache)


if __name__ == "__main__":
    unittest.main()

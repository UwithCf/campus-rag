import tempfile
import unittest
from pathlib import Path
from unittest import mock

from campus_rag.bm25 import BM25, tokenize
from campus_rag.engine import SearchEngine


class TokenizerTest(unittest.TestCase):
    def test_chinese_keeps_unigram_and_bigram(self):
        tokens = tokenize("奖学金")
        for token in ("奖", "学", "金", "奖学", "学金"):
            self.assertIn(token, tokens)

    def test_english_and_numbers(self):
        self.assertEqual(tokenize("Python 3.12"), ["python", "3", "12"])


class BM25Test(unittest.TestCase):
    def setUp(self):
        documents = [
            "国家奖学金奖励特别优秀的学生，标准为每生每年8000元。",
            "宿舍严禁使用大功率电器，不得私拉电线。",
            "补考仍不及格的学生应当重修该课程。",
        ]
        self.bm25 = BM25([tokenize(document) for document in documents])

    def test_scholarship_query(self):
        top = self.bm25.top_k("奖学金申请条件", k=1)
        self.assertEqual(top[0][0], 0)

    def test_retake_query(self):
        top = self.bm25.top_k("重修", k=1)
        self.assertEqual(top[0][0], 2)

    def test_non_positive_k_returns_empty(self):
        self.assertEqual(self.bm25.top_k("奖学金", k=0), [])
        self.assertEqual(self.bm25.top_k("奖学金", k=-3), [])


class BM25GuardTest(unittest.TestCase):
    """BM25 的两道入口校验。

    这两条分支平时走不到（上层总会先过滤空文档），但一旦触发就是
    ``ZeroDivisionError`` 或静默返回全零分——后者更糟：检索"成功"了，
    只是永远返回空结果，看起来像"资料里没有"。所以显式报错。
    """

    def test_empty_corpus_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            BM25([])
        self.assertIn("语料不能为空", str(ctx.exception))

    def test_all_empty_documents_are_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            BM25([[], []])
        self.assertIn("所有文档均为空", str(ctx.exception))


class EngineTest(unittest.TestCase):
    def test_search_returns_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "奖学金.txt").write_text("国家奖学金每年8000元。", encoding="utf-8")
            (root / "宿舍.txt").write_text("宿舍禁止使用大功率电器。", encoding="utf-8")
            engine = SearchEngine(root)
            results = engine.search("奖学金", top_k=1)
            self.assertEqual(results[0].source, "奖学金.txt")

    def test_documents_without_chunks_are_rejected(self):
        """文档读到了、但切不出片段（例如全文只有空白）：必须报错而不是建空索引。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "空白.txt").write_text("正文", encoding="utf-8")
            with (
                mock.patch("campus_rag.engine.chunk_text", return_value=[]),
                self.assertRaises(ValueError) as ctx,
            ):
                SearchEngine(root)
        self.assertIn("文档内容为空", str(ctx.exception))

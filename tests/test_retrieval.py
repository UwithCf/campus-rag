import tempfile
import unittest
from pathlib import Path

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


class EngineTest(unittest.TestCase):
    def test_search_returns_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "奖学金.txt").write_text(
                "国家奖学金每年8000元。", encoding="utf-8"
            )
            (root / "宿舍.txt").write_text(
                "宿舍禁止使用大功率电器。", encoding="utf-8"
            )
            engine = SearchEngine(root)
            results = engine.search("奖学金", top_k=1)
            self.assertEqual(results[0].source, "奖学金.txt")

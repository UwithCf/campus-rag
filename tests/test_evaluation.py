import unittest

from campus_rag.bm25 import SearchResult
from campus_rag.evaluation import (
    EvalQuestion,
    evaluate,
    first_relevant_rank,
    format_markdown,
    is_relevant,
)


def make_result(text, source, index=0, score=1.0):
    return SearchResult(text=text, source=source, index=index, score=score)


class RelevanceTest(unittest.TestCase):
    def test_keyword_match_ignores_source_document(self):
        question = EvalQuestion("q", "a.txt", ["奖学金"])
        result = make_result("国家奖学金每年8000元。", "b.txt")
        self.assertTrue(is_relevant(result, question))

    def test_missing_keyword_is_not_relevant(self):
        question = EvalQuestion("q", "a.txt", ["奖学金"])
        result = make_result("宿舍禁止使用大功率电器。", "a.txt")
        self.assertFalse(is_relevant(result, question))

    def test_source_is_used_when_keywords_are_empty(self):
        question = EvalQuestion("q", "a.txt", [])
        self.assertTrue(is_relevant(make_result("任意内容", "a.txt"), question))
        self.assertFalse(is_relevant(make_result("任意内容", "b.txt"), question))

    def test_first_relevant_rank(self):
        question = EvalQuestion("q", "a.txt", ["奖学金"])
        results = [
            make_result("宿舍规定", "b.txt"),
            make_result("奖学金申请", "a.txt"),
            make_result("奖学金评审", "c.txt"),
        ]
        self.assertEqual(first_relevant_rank(results, question), 2)

    def test_no_relevant_result(self):
        question = EvalQuestion("q", "a.txt", ["不存在"])
        self.assertIsNone(first_relevant_rank([make_result("内容", "a.txt")], question))


class FakeEngine:
    def search(self, query, top_k=5):
        if query == "q1":
            return [
                make_result("无关内容", "b.txt", score=9.0),
                make_result("奖学金申请条件", "a.txt", score=5.0),
            ]
        return []


class EvaluateTest(unittest.TestCase):
    def test_metrics(self):
        questions = [
            EvalQuestion("q1", "a.txt", ["奖学金"]),
            EvalQuestion("q2", "a.txt", ["不存在"]),
        ]
        report = evaluate(FakeEngine(), questions, k=5)
        self.assertEqual(report.total, 2)
        self.assertAlmostEqual(report.recall, 0.5)
        self.assertAlmostEqual(report.mrr, 0.25)
        self.assertAlmostEqual(report.top1, 0.0)
        self.assertEqual(report.rows[0].rank, 2)
        self.assertIsNone(report.rows[1].rank)

    def test_markdown_report(self):
        report = evaluate(
            FakeEngine(), [EvalQuestion("q1", "a.txt", ["奖学金"])], k=5
        )
        markdown = format_markdown(report)
        self.assertIn("Recall@5", markdown)
        self.assertIn("q1", markdown)
        self.assertIn("a.txt", markdown)


if __name__ == "__main__":
    unittest.main()

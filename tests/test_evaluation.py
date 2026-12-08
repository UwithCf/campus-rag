import json
import math
import tempfile
import unittest
from pathlib import Path

from campus_rag.bm25 import SearchResult
from campus_rag.evaluation import (
    EvalQuestion,
    evaluate,
    first_relevant_rank,
    format_markdown,
    is_relevant,
    load_questions,
    report_to_dict,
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
        self.assertAlmostEqual(report.hit3, 0.5)
        self.assertAlmostEqual(report.ndcg, 0.5 / math.log2(3))
        self.assertEqual(report.rows[0].rank, 2)
        self.assertIsNone(report.rows[1].rank)

    def test_markdown_report(self):
        report = evaluate(
            FakeEngine(), [EvalQuestion("q1", "a.txt", ["奖学金"])], k=5
        )
        markdown = format_markdown(report)
        self.assertIn("Recall@5", markdown)
        self.assertIn("Hit@3", markdown)
        self.assertIn("nDCG@5", markdown)
        self.assertIn("q1", markdown)
        self.assertIn("a.txt", markdown)

    def test_report_to_dict(self):
        report = evaluate(
            FakeEngine(), [EvalQuestion("q1", "a.txt", ["奖学金"])], k=5
        )
        payload = report_to_dict(report)
        self.assertEqual(payload["k"], 5)
        self.assertEqual(payload["total"], 1)
        self.assertAlmostEqual(payload["metrics"]["mrr"], 0.5)
        self.assertEqual(payload["rows"][0]["rank"], 2)

    def test_zero_k_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(FakeEngine(), [], k=0)

    def test_load_questions_validates_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            path.write_text(
                json.dumps({"question": "q1", "expected_source": "a.txt"}),
                encoding="utf-8",
            )
            questions = load_questions(path)
        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0].question, "q1")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            path.write_text('{"question": "q1"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_questions(path)

    def test_load_questions_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            rows = [
                {"question": "q1", "expected_source": "a.txt"},
                {"question": "q1", "expected_source": "b.txt"},
            ]
            path.write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                load_questions(path)


if __name__ == "__main__":
    unittest.main()

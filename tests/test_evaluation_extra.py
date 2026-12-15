"""评测模块的边角用例。

`load_questions` 是唯一读用户输入（评测题 JSONL）的入口，报错信息里带行号，
出错时用户要靠这个行号回到文件里改。所以每条校验分支都要有一条测试钉住，
否则某次重构把行号算错，用户就只能盲猜。
"""

import json
import tempfile
import unittest
from pathlib import Path

from campus_rag.bm25 import SearchResult
from campus_rag.evaluation import (
    EvalQuestion,
    EvalReport,
    EvalRow,
    evaluate,
    format_markdown,
    load_questions,
)


def write_lines(tmp, lines):
    path = Path(tmp) / "questions.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


class LoadQuestionsErrorTest(unittest.TestCase):
    def test_blank_lines_are_skipped(self):
        """空行要跳过，且不能让后面的行号错位。

        行号是按文件真实行号算的（enumerate 在 strip 之前），所以第 3 行
        出问题时必须报“第 3 行”，不能报成“第 2 行有效行”。
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = write_lines(
                tmp,
                [
                    "",
                    json.dumps({"question": "q1", "expected_source": "a.txt"}),
                    "   ",
                    json.dumps({"question": "q2", "expected_source": "b.txt"}),
                    "",
                ],
            )
            questions = load_questions(path)
        self.assertEqual([q.question for q in questions], ["q1", "q2"])

    def test_broken_json_reports_real_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_lines(
                tmp,
                [
                    json.dumps({"question": "q1", "expected_source": "a.txt"}),
                    "{不是 JSON",
                ],
            )
            with self.assertRaises(ValueError) as context:
                load_questions(path)
        self.assertIn("第 2 行", str(context.exception))
        self.assertIn("不是合法 JSON", str(context.exception))

    def test_non_object_line_is_rejected(self):
        """JSON 合法但不是对象（数组/字符串/数字）也要拦住。

        直接 `.get` 会抛 AttributeError，用户看到的是一段谁也没法处理的
        traceback，所以这里必须转成带行号的 ValueError。
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = write_lines(tmp, ['["q1", "a.txt"]'])
            with self.assertRaises(ValueError) as context:
                load_questions(path)
        self.assertIn("第 1 行", str(context.exception))
        self.assertIn("必须是 JSON 对象", str(context.exception))

    def test_missing_question_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_lines(tmp, ['{"expected_source": "a.txt"}'])
            with self.assertRaises(ValueError) as context:
                load_questions(path)
        self.assertIn("缺少 question", str(context.exception))

    def test_blank_question_field_is_treated_as_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_lines(tmp, [json.dumps({"question": "   ", "expected_source": "a.txt"})])
            with self.assertRaises(ValueError) as context:
                load_questions(path)
        self.assertIn("缺少 question", str(context.exception))

    def test_missing_expected_source_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_lines(tmp, [json.dumps({"question": "q1"})])
            with self.assertRaises(ValueError) as context:
                load_questions(path)
        self.assertIn("缺少 expected_source", str(context.exception))

    def test_keywords_must_be_string_array(self):
        for bad in ({"keywords": "奖学金"}, {"keywords": [1, 2]}, {"keywords": [None]}):
            with tempfile.TemporaryDirectory() as tmp:
                path = write_lines(
                    tmp,
                    [json.dumps({"question": "q1", "expected_source": "a.txt", **bad})],
                )
                with self.assertRaises(ValueError) as context:
                    load_questions(path)
            self.assertIn("keywords 必须是字符串数组", str(context.exception))

    def test_keywords_are_trimmed_and_blank_ones_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_lines(
                tmp,
                [
                    json.dumps(
                        {
                            "question": "q1",
                            "expected_source": "a.txt",
                            "keywords": ["  奖学金 ", "", "   "],
                        }
                    )
                ],
            )
            questions = load_questions(path)
        self.assertEqual(questions[0].keywords, ["奖学金"])

    def test_missing_keywords_default_to_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_lines(tmp, [json.dumps({"question": "q1", "expected_source": "a.txt"})])
            questions = load_questions(path)
        self.assertEqual(questions[0].keywords, [])

    def test_empty_file_yields_no_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_lines(tmp, [])
            self.assertEqual(load_questions(path), [])


class RankFirstTest(unittest.TestCase):
    """rank == 1 才计入 Top-1，rank == 3 仍要计入 Hit@3。"""

    class Engine:
        def search(self, query, top_k=5):
            if query == "first":
                return [
                    SearchResult(text="奖学金每年8000元", source="a.txt", index=0, score=9.0),
                    SearchResult(text="无关", source="b.txt", index=0, score=1.0),
                ]
            return [
                SearchResult(text="无关一", source="b.txt", index=0, score=9.0),
                SearchResult(text="无关二", source="c.txt", index=0, score=8.0),
                SearchResult(text="奖学金评审办法", source="a.txt", index=0, score=2.0),
            ]

    def test_top1_and_hit3_are_counted_separately(self):
        questions = [
            EvalQuestion("first", "a.txt", ["奖学金"]),
            EvalQuestion("third", "a.txt", ["奖学金"]),
        ]
        report = evaluate(self.Engine(), questions, k=5)
        self.assertAlmostEqual(report.top1, 0.5)
        self.assertAlmostEqual(report.hit3, 1.0)
        self.assertAlmostEqual(report.recall, 1.0)
        self.assertEqual([row.rank for row in report.rows], [1, 3])

    def test_empty_question_list_does_not_divide_by_zero(self):
        """空评测集要给全 0，不能 ZeroDivisionError。"""
        report = evaluate(self.Engine(), [], k=3)
        self.assertEqual(report.total, 0)
        self.assertEqual(report.recall, 0.0)
        self.assertEqual(report.mrr, 0.0)
        self.assertEqual(report.ndcg, 0.0)
        self.assertEqual(report.rows, [])

    def test_engine_returning_nothing_is_safe(self):
        class EmptyEngine:
            def search(self, query, top_k=5):
                return []

        report = evaluate(EmptyEngine(), [EvalQuestion("none", "a.txt", ["x"])], k=3)
        self.assertIsNone(report.rows[0].rank)
        self.assertIsNone(report.rows[0].top_source)
        self.assertEqual(report.rows[0].top_score, 0.0)

    def test_rank_beyond_three_is_not_hit3(self):
        """第 4 名命中只算 Recall/MRR，不能算进 Hit@3。

        ``if rank <= 3`` 的"否"分支平时很难走到——评测集里相关片段通常
        都在前三。这里专门构造一个排第四的结果，钉住这个上界。
        """

        class DeepEngine:
            def search(self, query, top_k=5):
                return [
                    SearchResult(text="无关一", source="b.txt", index=0, score=9.0),
                    SearchResult(text="无关二", source="c.txt", index=0, score=8.0),
                    SearchResult(text="无关三", source="d.txt", index=0, score=7.0),
                    SearchResult(text="奖学金评审办法", source="a.txt", index=0, score=2.0),
                ]

        report = evaluate(DeepEngine(), [EvalQuestion("deep", "a.txt", ["奖学金"])], k=5)
        self.assertEqual(report.rows[0].rank, 4)
        self.assertAlmostEqual(report.recall, 1.0)
        self.assertAlmostEqual(report.mrr, 0.25)
        self.assertAlmostEqual(report.top1, 0.0)
        self.assertAlmostEqual(report.hit3, 0.0)


class MarkdownNotesTest(unittest.TestCase):
    def make_report(self):
        rows = [
            EvalRow(
                question="请假|谁批\n三天内",
                expected_source="手册|一.txt",
                rank=1,
                top_source="手册|一.txt",
                top_score=7.5,
            ),
            EvalRow(
                question="图书馆几点关门",
                expected_source="手册二.txt",
                rank=None,
                top_source=None,
                top_score=0.0,
            ),
        ]
        return EvalReport(
            k=5,
            total=2,
            recall=0.5,
            mrr=0.5,
            top1=0.5,
            hit3=0.5,
            ndcg=0.5,
            rows=rows,
        )

    def test_notes_are_rendered_as_bullets(self):
        markdown = format_markdown(self.make_report(), notes=["语料：data/ 下 3 篇", "引擎：BM25"])
        self.assertIn("- 语料：data/ 下 3 篇", markdown)
        self.assertIn("- 引擎：BM25", markdown)

    def test_empty_notes_adds_nothing(self):
        without = format_markdown(self.make_report())
        with_empty = format_markdown(self.make_report(), notes=[])
        self.assertEqual(without, with_empty)

    def test_custom_title(self):
        self.assertTrue(
            format_markdown(self.make_report(), title="混合检索报告").startswith("# 混合检索报告")
        )

    def test_pipe_and_newline_in_cells_are_escaped(self):
        """题目里的 `|` 会把 Markdown 表格拆成多列，必须转义；换行会让表格断行。"""
        markdown = format_markdown(self.make_report())
        self.assertIn("请假\\|谁批 三天内", markdown)
        self.assertIn("手册\\|一.txt", markdown)
        # 未命中的行要显示“未命中”和占位符，不能是空洞
        self.assertIn("未命中", markdown)
        self.assertIn("—", markdown)

    def test_ends_with_single_newline(self):
        markdown = format_markdown(self.make_report())
        self.assertTrue(markdown.endswith("\n"))
        self.assertFalse(markdown.endswith("\n\n"))


if __name__ == "__main__":
    unittest.main()

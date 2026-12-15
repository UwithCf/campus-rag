import json
import math
import subprocess
import sys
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
        report = evaluate(FakeEngine(), [EvalQuestion("q1", "a.txt", ["奖学金"])], k=5)
        markdown = format_markdown(report)
        self.assertIn("Recall@5", markdown)
        self.assertIn("Hit@3", markdown)
        self.assertIn("nDCG@5", markdown)
        self.assertIn("q1", markdown)
        self.assertIn("a.txt", markdown)

    def test_report_to_dict(self):
        report = evaluate(FakeEngine(), [EvalQuestion("q1", "a.txt", ["奖学金"])], k=5)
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
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_questions(path)


class EvaluateScriptReportPolicyTest(unittest.TestCase):
    """守住 `evaluate.py` 的报告落盘策略。

    以前 `--report` 默认就是仓库里的 `eval/report.md`，裸跑一次就把存档的
    BM25 基线覆盖成别的模式的结果，README 却还写着「report.md 是 BM25 报告」。
    这里用 subprocess 真跑脚本，确认默认不写文件、显式指定才写。
    """

    REPO = Path(__file__).resolve().parent.parent
    SCRIPT = REPO / "scripts" / "evaluate.py"

    def run_script(self, *args):
        # cwd 固定在仓库根，--data 指到 data/，避免依赖调用者的目录。
        cmd = [
            sys.executable,
            str(self.SCRIPT),
            "--data",
            str(self.REPO / "data"),
            *args,
        ]
        return subprocess.run(
            cmd,
            cwd=str(self.REPO),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

    def test_default_does_not_write_any_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = {p.name for p in Path(tmp).iterdir()}
            proc = self.run_script("--k", "3")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("报告未落盘", proc.stdout)
            self.assertEqual({p.name for p in Path(tmp).iterdir()}, before)

    def test_archived_report_is_not_touched_by_bare_run(self):
        # 关键回归：仓库里的 eval/report.md 在裸跑前后必须字节相同。
        archived = self.REPO / "eval" / "report.md"
        self.assertTrue(archived.exists(), "评测存档报告不见了")
        before = archived.read_bytes()
        proc = self.run_script("--k", "3")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(
            archived.read_bytes(),
            before,
            "裸跑覆盖了 eval/report.md，存档报告被污染",
        )

    def test_explicit_report_path_writes_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "custom.md"
            proc = self.run_script("--k", "3", "--report", str(target))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(target.exists(), "显式 --report 没有写出文件")
            text = target.read_text(encoding="utf-8")
            self.assertIn("检索评测报告", text)
            self.assertIn("Recall@3", text)


class EvaluateScriptOutputTest(unittest.TestCase):
    """`evaluate.py` 的 `--json` 与 `--min-*` 门槛行为。

    这两块是给 CI 和自动化用的：`--json` 要能被 `json.loads` 直接解析，
    `--min-*` 要在指标不达标时返回非 0——否则「CI 里跑评测」等于只打印
    了一屏数字，退化不会让流水线变红。
    """

    REPO = Path(__file__).resolve().parent.parent
    SCRIPT = REPO / "scripts" / "evaluate.py"

    def run_script(self, *args):
        cmd = [
            sys.executable,
            str(self.SCRIPT),
            "--data",
            str(self.REPO / "data"),
            *args,
        ]
        return subprocess.run(
            cmd,
            cwd=str(self.REPO),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

    def test_json_output_is_parsable(self):
        proc = self.run_script("--k", "3", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["k"], 3)
        self.assertIn("metrics", payload)
        self.assertEqual(set(payload["metrics"]), {"recall", "mrr", "top1", "hit3", "ndcg"})
        self.assertEqual(len(payload["rows"]), payload["total"])
        self.assertIn("mode", payload)

    def test_thresholds_pass_returns_zero(self):
        # 下限全部取 0，任何正常结果都该过；这条守住「不该报错时别报错」。
        proc = self.run_script("--k", "3", "--min-recall", "0", "--min-ndcg", "0")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("未达标", proc.stderr)

    def test_threshold_failure_returns_nonzero(self):
        proc = self.run_script("--k", "3", "--min-recall", "1.0", "--min-mrr", "1.0")
        self.assertEqual(proc.returncode, 1, "MRR 不可能到 1.0，必须返回 1")
        self.assertIn("未达标", proc.stderr)

    def test_threshold_out_of_range_is_rejected(self):
        for flag in ("--min-recall", "--min-mrr", "--min-ndcg"):
            with self.subTest(flag=flag):
                proc = self.run_script("--k", "3", flag, "1.5")
                self.assertEqual(proc.returncode, 2, proc.stdout)
                self.assertIn("必须在 0~1 之间", proc.stderr)

    def test_zero_k_is_rejected(self):
        proc = self.run_script("--k", "0")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--k 必须大于 0", proc.stderr)


if __name__ == "__main__":
    unittest.main()

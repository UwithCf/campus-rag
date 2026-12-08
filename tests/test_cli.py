"""命令行入口的行为测试。

CLI 是项目的主入口，README 里所有示例都经由它；这里覆盖参数解析、
JSON 输出契约、错误码，以及 `python -m campus_rag.cli` 的入口守卫。
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from campus_rag import cli


class CLITestCase(unittest.TestCase):
    """在临时知识库上跑 CLI，避免依赖仓库里的样例数据。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        (self.data / "手册.txt").write_text(
            "第四章 奖学金与助学金\n"
            "第九条 学校设立国家奖学金，标准为每生每年8000元。\n"
            "第十条 申请奖学金的基本条件包括学习成绩优良，综合素质测评排名靠前。\n",
            encoding="utf-8",
        )
        (self.data / "宿舍.txt").write_text(
            "宿舍严禁使用大功率电器，不得私拉电线。",
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *argv):
        """运行 CLI 并捕获标准输出/错误，返回 (code, stdout, stderr)。"""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["--data", str(self.data), *argv])
        return code, out.getvalue(), err.getvalue()


class ParserTest(unittest.TestCase):
    def test_defaults(self):
        args = cli.build_parser().parse_args(["奖学金"])
        self.assertEqual(args.top_k, 3)
        self.assertEqual(args.chunk_size, 300)
        self.assertFalse(args.hybrid)
        self.assertFalse(args.json)
        self.assertFalse(args.answer)

    def test_multiple_words_join_into_one_question(self):
        args = cli.build_parser().parse_args(["奖学金", "怎么", "申请"])
        self.assertEqual(args.question, ["奖学金", "怎么", "申请"])

    def test_version_exits_zero(self):
        with self.assertRaises(SystemExit) as context:
            cli.main(["--version"])
        self.assertEqual(context.exception.code, 0)


class SearchTest(CLITestCase):
    def test_text_output_contains_source(self):
        code, out, _ = self.run_cli("奖学金")
        self.assertEqual(code, 0)
        self.assertIn("问题：奖学金", out)
        self.assertIn("手册.txt", out)

    def test_json_output_is_valid_and_stable(self):
        code, out, _ = self.run_cli("奖学金", "--json")
        self.assertEqual(code, 0)
        payload = json.loads(out)

        # 契约字段必须存在，脚本依赖它们
        self.assertEqual(payload["question"], "奖学金")
        self.assertIn("mode", payload)
        self.assertIsInstance(payload["results"], list)
        self.assertTrue(payload["results"])

        first = payload["results"][0]
        for key in ("text", "source", "index", "score"):
            self.assertIn(key, first)
        self.assertEqual(first["source"], "手册.txt")

    def test_json_output_has_no_human_chrome(self):
        """JSON 模式下 stdout 必须是纯 JSON，不能混入标题或空行。"""
        _, out, _ = self.run_cli("奖学金", "--json")
        self.assertTrue(out.lstrip().startswith("{"))
        json.loads(out)  # 解析失败即说明混入了非 JSON 内容

    def test_no_result_still_succeeds(self):
        """检索不到时也必须正常退出，不能崩。

        注意：分词是“单字 + bigram”，中文里几乎任何句子都会和语料共享
        单个字（如“不”“的”），所以 BM25 通常仍会返回低分结果。这里只
        断言结构合法与退出码，不断言结果为空。
        """
        code, out, _ = self.run_cli("zzzzqqqxxx", "--json")
        self.assertEqual(code, 0)
        self.assertIsInstance(json.loads(out)["results"], list)

    def test_top_k_is_respected(self):
        _, out, _ = self.run_cli("奖学金", "--json", "--top-k", "1")
        self.assertLessEqual(len(json.loads(out)["results"]), 1)

    def test_expanded_query_is_reported(self):
        """口语词被改写时，JSON 里要能看出改写了什么。"""
        _, out, _ = self.run_cli("挂科", "--json")
        payload = json.loads(out)
        if "expanded_query" in payload:
            self.assertNotEqual(payload["expanded_query"], "挂科")

    def test_no_expand_disables_rewrite(self):
        _, out, _ = self.run_cli("挂科", "--json", "--no-expand")
        self.assertNotIn("expanded_query", json.loads(out))

    def test_hybrid_mode_is_reported(self):
        _, out, _ = self.run_cli("奖学金", "--json", "--hybrid")
        self.assertIn("hybrid", json.loads(out)["mode"])


class AnswerTest(CLITestCase):
    """未配置 API 时，--answer 必须给出可操作的提示而不是崩溃。"""

    def setUp(self):
        super().setUp()
        self.saved = {
            key: os.environ.pop(key, None)
            for key in (
                "CAMPUS_RAG_API_KEY",
                "CAMPUS_RAG_BASE_URL",
                "CAMPUS_RAG_MODEL",
            )
        }

    def tearDown(self):
        for key, value in self.saved.items():
            if value is not None:
                os.environ[key] = value
        super().tearDown()

    def test_missing_env_returns_code_2_with_help(self):
        code, _, err = self.run_cli("奖学金", "--answer")
        self.assertEqual(code, 2)
        self.assertIn("CAMPUS_RAG_API_KEY", err)

    def test_json_mode_reports_missing_env(self):
        code, _, _ = self.run_cli("奖学金", "--answer", "--json")
        self.assertEqual(code, 2)

    def test_json_without_question_is_rejected(self):
        code, out, _ = self.run_cli("--json")
        self.assertEqual(code, 2)
        self.assertIn("error", json.loads(out))


class EntrypointTest(unittest.TestCase):
    """回归：cli.py 曾缺少 __main__ 守卫，`python -m campus_rag.cli` 会
    静默退出（exit 0、无任何输出），这是最难发现的失败方式。"""

    def test_module_has_main_guard(self):
        source = Path(cli.__file__).read_text(encoding="utf-8")
        self.assertIn('if __name__ == "__main__":', source)

    def test_main_is_callable_and_returns_int(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.txt").write_text("奖学金", encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli.main(["--data", tmp, "奖学金", "--json"])
            self.assertIsInstance(code, int)
            self.assertEqual(code, 0)
            self.assertTrue(out.getvalue().strip())


if __name__ == "__main__":
    unittest.main()

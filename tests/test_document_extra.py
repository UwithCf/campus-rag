"""文档加载的容错边界。

重点是"一个坏文件不能拖垮整个知识库"和"缺可选依赖要大声说"这两条线，
它们是 `docs` 里对用户承诺过的行为。
"""

import logging
import sys
import tempfile
import threading
import time
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from campus_rag.document import (
    PDF_HINT,
    PDFUnavailableError,
    _decode,
    _quiet_pdf_logs,
    _read_pdf,
    load_document,
    load_documents,
    pdf_available,
    skipped_documents,
)


class QuietPdfLogsTest(unittest.TestCase):
    def test_overlapping_contexts_are_serialized_and_restore_level(self):
        logger = logging.getLogger("pypdf")
        previous = logger.level
        logger.setLevel(logging.WARNING)
        first_entered = threading.Event()
        release_first = threading.Event()
        second_about = threading.Event()
        second_entered = threading.Event()

        def first():
            with _quiet_pdf_logs():
                first_entered.set()
                release_first.wait(5)

        def second():
            second_about.set()
            with _quiet_pdf_logs():
                second_entered.set()

        try:
            worker_a = threading.Thread(target=first)
            worker_a.start()
            self.assertTrue(first_entered.wait(5))
            worker_b = threading.Thread(target=second)
            worker_b.start()
            self.assertTrue(second_about.wait(5))
            time.sleep(0.05)
            self.assertFalse(second_entered.is_set())
            self.assertEqual(logger.level, logging.ERROR)
            release_first.set()
            worker_a.join(5)
            worker_b.join(5)
            self.assertTrue(second_entered.is_set())
            self.assertEqual(logger.level, logging.WARNING)
        finally:
            release_first.set()
            logger.setLevel(previous)


class DecodeTest(unittest.TestCase):
    def test_plain_utf8(self):
        self.assertEqual(_decode("校园".encode()), "校园")

    def test_utf8_with_bom_is_stripped(self):
        self.assertEqual(_decode("\ufeff校园".encode()), "校园")

    def test_gb18030_legacy_file_is_readable(self):
        """学校的老文件常常是 GBK，不能要求用户先转码。"""
        self.assertEqual(_decode("奖学金评定办法".encode("gb18030")), "奖学金评定办法")

    def test_undecodable_bytes_fall_back_to_replacement(self):
        """三种编码全失败时不能抛异常，宁可带替换符也要把内容给出来。"""
        text = _decode(b"\xff\xfe\x81\xff")
        self.assertIn("\ufffd", text)


class PdfAvailableTest(unittest.TestCase):
    def test_missing_pypdf_reports_false(self):
        with mock.patch.dict(sys.modules, {"pypdf": None}):
            self.assertFalse(pdf_available())

    @unittest.skipUnless(pdf_available(), "未安装可选依赖 pypdf")
    def test_present_pypdf_reports_true(self):
        self.assertTrue(pdf_available())


def _fake_pypdf(reader):
    module = types.ModuleType("pypdf")
    module.PdfReader = lambda path: reader  # noqa: ARG005
    return module


class _BrokenPage:
    def extract_text(self):
        raise RuntimeError("这一页坏了")


class _GoodPage:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


class ReadPdfPagesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = self.root / "x.pdf"
        self.path.write_bytes(b"%PDF-1.4\n")

    def tearDown(self):
        self.tmp.cleanup()

    def read_with(self, pages):
        reader = types.SimpleNamespace(pages=pages)
        with mock.patch.dict(sys.modules, {"pypdf": _fake_pypdf(reader)}):
            return _read_pdf(self.path)

    def test_single_broken_page_does_not_kill_others(self):
        text = self.read_with([_BrokenPage(), _GoodPage("第二页内容")])
        self.assertEqual(text, "第二页内容")

    def test_page_without_text_layer_is_dropped(self):
        text = self.read_with([_GoodPage(None or ""), _GoodPage("   ")])
        self.assertEqual(text, "")

    def test_pages_are_joined_with_blank_line(self):
        text = self.read_with([_GoodPage("甲"), _GoodPage("乙")])
        self.assertEqual(text, "甲\n\n乙")


class LoadDocumentsEdgeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_single_file_path_is_accepted(self):
        path = self.root / "one.txt"
        path.write_text("正文。", encoding="utf-8")
        documents = load_documents(path)
        self.assertEqual([document.name for document in documents], ["one.txt"])

    def test_missing_directory_raises(self):
        with self.assertRaises(FileNotFoundError) as context:
            load_documents(self.root / "nope")
        self.assertIn("文档目录不存在", str(context.exception))

    def test_unsupported_suffix_is_ignored(self):
        (self.root / "image.png").write_bytes(b"\x89PNG")
        (self.root / "ok.txt").write_text("正文。", encoding="utf-8")
        names = [document.name for document in load_documents(self.root)]
        self.assertEqual(names, ["ok.txt"])

    def test_readme_is_skipped(self):
        """README 是给开发者看的说明，不该混进用户问答的资料里。"""
        (self.root / "README.md").write_text("这是项目说明。", encoding="utf-8")
        (self.root / "rule.md").write_text("这是校规。", encoding="utf-8")
        names = [document.name for document in load_documents(self.root)]
        self.assertEqual(names, ["rule.md"])

    def test_empty_non_pdf_is_dropped_silently(self):
        (self.root / "blank.txt").write_text("   \n\n", encoding="utf-8")
        (self.root / "ok.txt").write_text("正文。", encoding="utf-8")
        names = [document.name for document in load_documents(self.root)]
        self.assertEqual(names, ["ok.txt"])

    def test_bad_docx_is_recorded_not_fatal(self):
        (self.root / "broken.docx").write_bytes(b"not a zip")
        (self.root / "ok.txt").write_text("正文。", encoding="utf-8")
        names = [document.name for document in load_documents(self.root)]
        self.assertEqual(names, ["ok.txt"])
        skipped = skipped_documents()
        self.assertEqual(len(skipped), 1)
        self.assertIn("broken.docx", skipped[0])

    def test_skipped_list_is_reset_between_runs(self):
        (self.root / "broken.docx").write_bytes(b"not a zip")
        load_documents(self.root)
        self.assertTrue(skipped_documents())
        load_documents(self.root)
        self.assertEqual(len(skipped_documents()), 1)

    def test_missing_pdf_dependency_is_loud_not_silent(self):
        """缺 pypdf 是环境问题：必须抛出来，不能当成"坏文件"跳过。"""
        (self.root / "handbook.pdf").write_bytes(b"%PDF-1.4\n")
        with (
            mock.patch(
                "campus_rag.document.load_document",
                side_effect=PDFUnavailableError(PDF_HINT),
            ),
            self.assertRaises(PDFUnavailableError) as context,
        ):
            load_documents(self.root)
        self.assertIn("pip install pypdf", str(context.exception))

    def test_only_empty_pdfs_reports_ocr_hint(self):
        empty = types.SimpleNamespace(pages=[])
        with mock.patch.dict(sys.modules, {"pypdf": _fake_pypdf(empty)}):
            (self.root / "scan.pdf").write_bytes(b"%PDF-1.4\n")
            with self.assertRaises(ValueError) as context:
                load_documents(self.root)
        self.assertIn("OCR", str(context.exception))
        self.assertIn("scan.pdf", str(context.exception))

    def test_all_empty_gives_empty_list(self):
        self.assertEqual(load_documents(self.root), [])

    def test_nested_directories_are_walked(self):
        sub = self.root / "2026" / "秋季"
        sub.mkdir(parents=True)
        (sub / "deep.txt").write_text("深层文档。", encoding="utf-8")
        names = [document.name for document in load_documents(self.root)]
        self.assertEqual(names, ["deep.txt"])


class LoadDocumentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_markdown_is_read_as_plain_text(self):
        path = self.root / "a.md"
        path.write_text("# 标题\n\n正文。", encoding="utf-8")
        document = load_document(path)
        self.assertIn("正文。", document.text)

    def test_docx_paragraphs_keep_blank_line_between(self):
        xml = (
            '<w:document xmlns:w="http://schemas.openxmlformats.org/'
            'wordprocessingml/2006/main"><w:body>'
            "<w:p><w:r><w:t>第一段</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>  </w:t></w:r></w:p>"
            "<w:p><w:r><w:t>第二段</w:t></w:r></w:p>"
            "</w:body></w:document>"
        )
        path = self.root / "b.docx"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", xml)
        self.assertEqual(load_document(path).text, "第一段\n\n第二段")


if __name__ == "__main__":
    unittest.main()

import logging
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from campus_rag.chunker import chunk_text
from campus_rag.document import (
    SUPPORTED_SUFFIXES,
    PDFUnavailableError,
    _read_pdf,
    load_document,
    load_documents,
    pdf_available,
    skipped_documents,
)


class ChunkerTest(unittest.TestCase):
    def test_long_text_is_split_with_limit(self):
        text = "这是第一句话。" * 200
        chunks = chunk_text(text, "test.txt", size=100, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.text) <= 100 for chunk in chunks))

    def test_overlap_is_kept(self):
        text = "第一句。" + "第二句。" * 40
        chunks = chunk_text(text, "test.txt", size=40, overlap=8)
        self.assertGreater(len(chunks), 1)
        self.assertIn(chunks[0].text[-8:], chunks[1].text)


class DocxTest(unittest.TestCase):
    def test_read_docx_without_third_party_library(self):
        xml = (
            '<w:document xmlns:w="http://schemas.openxmlformats.org/'
            'wordprocessingml/2006/main"><w:body><w:p><w:r>'
            "<w:t>你好，校园知识库。</w:t></w:r></w:p></w:body></w:document>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.docx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("word/document.xml", xml)
            document = load_document(path)
            self.assertIn("你好", document.text)


class PDFTest(unittest.TestCase):
    """PDF 是可选依赖：装了能读，没装要给明确提示而不是崩溃。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_minimal_pdf(self, name: str, lines: list[str]) -> Path:
        """手写一个带文字层的最小 PDF，用来验证解析链路真的通。"""
        content = "BT /F1 12 Tf 50 700 Td 14 TL\n"
        for line in lines:
            content += f"({line}) Tj T*\n"
        content += "ET"
        stream = content.encode("latin-1")

        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        ]
        out = bytearray(b"%PDF-1.4\n")
        offsets = []
        for index, body in enumerate(objects, start=1):
            offsets.append(len(out))
            out += f"{index} 0 obj\n".encode() + body + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(objects) + 1}\n".encode()
        out += b"0000000000 65535 f \n"
        for offset in offsets:
            out += f"{offset:010d} 00000 n \n".encode()
        out += (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        ).encode()

        path = self.root / name
        path.write_bytes(bytes(out))
        return path

    def test_pdf_suffix_is_supported(self):
        self.assertIn(".pdf", SUPPORTED_SUFFIXES)

    @unittest.skipUnless(pdf_available(), "未安装 pypdf")
    def test_reads_text_layer(self):
        self.write_minimal_pdf("handbook.pdf", ["Article 1 Attend classes."])
        documents = load_documents(self.root)
        self.assertEqual(len(documents), 1)
        self.assertIn("Attend classes", documents[0].text)

    def test_missing_dependency_raises_clear_hint(self):
        """没装 pypdf 时必须给出可操作的提示，而不是 ImportError。"""
        path = self.root / "x.pdf"
        path.write_bytes(b"%PDF-1.4\n")
        with (
            mock.patch.dict(sys.modules, {"pypdf": None}),
            self.assertRaises(PDFUnavailableError) as context,
        ):
            _read_pdf(path)
        self.assertIn("pip install pypdf", str(context.exception))

    @unittest.skipUnless(pdf_available(), "未安装 pypdf")
    def test_broken_pdf_does_not_break_whole_load(self):
        """一个坏 PDF 不该让整个知识库加载失败。

        需要 pypdf 在场才有意义：没装时 `load_documents` 会按设计抛
        `PDFUnavailableError`（缺可选依赖要大声告诉用户，而不是静默跳过），
        那是另一个测试覆盖的行为，不是「坏文件被跳过」。
        """
        (self.root / "broken.pdf").write_bytes(b"%PDF-1.4\nnot really a pdf")
        (self.root / "ok.txt").write_text("奖学金每年8000元。", encoding="utf-8")

        documents = load_documents(self.root)
        names = [document.name for document in documents]
        self.assertIn("ok.txt", names)
        # 坏文件被记录而不是抛异常
        self.assertTrue(skipped_documents())

    @unittest.skipUnless(pdf_available(), "未安装 pypdf")
    def test_broken_pdf_does_not_log_noise(self):
        """坏 PDF 的原因由我们自己抛 ValueError 说明，pypdf 不必再喊一遍。

        pypdf 遇到损坏文件会 `logging.warning("EOF marker not found")`，
        这行会直接出现在 CLI 和测试输出里，看起来像程序出错。读取期间
        应该被压掉，读完还要把 logger 级别还原，不能污染调用方配置。
        """
        path = self.root / "broken.pdf"
        path.write_bytes(b"%PDF-1.4\nnot really a pdf")

        with self.assertNoLogs("pypdf", level="WARNING"), self.assertRaises(ValueError):
            _read_pdf(path)

        # 只在读取期间降级，退出后必须还原（默认 NOTSET）
        self.assertEqual(logging.getLogger("pypdf").level, logging.NOTSET)

    @unittest.skipUnless(pdf_available(), "未安装 pypdf")
    def test_broken_pdf_restores_caller_log_level(self):
        """调用方自己调过 pypdf 的日志级别，读完不能被我们改成别的值。"""
        logger = logging.getLogger("pypdf")
        logger.setLevel(logging.DEBUG)
        self.addCleanup(logger.setLevel, logging.NOTSET)

        path = self.root / "broken.pdf"
        path.write_bytes(b"%PDF-1.4\nnot really a pdf")
        with self.assertRaises(ValueError):
            _read_pdf(path)

        self.assertEqual(logger.level, logging.DEBUG)

    @unittest.skipUnless(pdf_available(), "未安装 pypdf")
    def test_blank_pdf_reports_ocr_hint(self):
        """扫描件抽不出文字时，要提示需要 OCR 而不是静默返回空。"""
        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        target = self.root / "scan.pdf"
        with target.open("wb") as handle:
            writer.write(handle)

        with self.assertRaises(ValueError) as context:
            load_documents(self.root)
        self.assertIn("OCR", str(context.exception))

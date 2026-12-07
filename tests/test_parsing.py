import tempfile
import unittest
import zipfile
from pathlib import Path

from campus_rag.chunker import chunk_text
from campus_rag.document import load_document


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

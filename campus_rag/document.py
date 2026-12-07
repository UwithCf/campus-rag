"""文档加载：支持 .txt / .md / .docx，全部基于 Python 标准库。"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

SUPPORTED_SUFFIXES = {".txt", ".md", ".docx"}
_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030")
_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass(frozen=True)
class Document:
    """一篇原始文档。"""

    name: str
    text: str


def _decode(raw: bytes) -> str:
    """按常见编码依次尝试解码，兼容 GBK 编码的旧文件。"""
    for encoding in _ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _read_docx(path: Path) -> str:
    """直接读取 docx 压缩包内的 document.xml，避免引入第三方库。"""
    with zipfile.ZipFile(path) as archive:
        xml_bytes = archive.read("word/document.xml")
    root = ElementTree.fromstring(xml_bytes)

    paragraphs: list[str] = []
    for paragraph in root.iter(f"{_WORD_NS}p"):
        text = "".join(
            node.text or "" for node in paragraph.iter(f"{_WORD_NS}t")
        ).strip()
        if text:
            paragraphs.append(text)
    return "\n\n".join(paragraphs)


def load_document(path: Path) -> Document:
    """加载单个文档。"""
    path = Path(path)
    if path.suffix.lower() == ".docx":
        text = _read_docx(path)
    else:
        text = _decode(path.read_bytes())
    return Document(name=path.name, text=text)


def load_documents(root: str | Path) -> list[Document]:
    """递归加载目录下所有受支持的文档；也接受单个文件路径。"""
    root = Path(root)
    if root.is_file():
        return [load_document(root)]
    if not root.exists():
        raise FileNotFoundError(f"文档目录不存在：{root}")

    documents: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.name.lower().startswith("readme"):
            continue
        document = load_document(path)
        if document.text.strip():
            documents.append(document)
    return documents

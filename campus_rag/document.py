"""文档加载：支持 .txt / .md / .docx / .pdf。

txt、md、docx 全部基于标准库实现，零依赖即可运行。

PDF 需要额外的解析库，因此做成**可选依赖**：装了 ``pypdf`` 就能读 PDF，
没装时给出明确提示而不是报错崩溃。这样核心的零依赖特性不受影响，
又能接上学校真实发布的手册（绝大多数是 PDF）。
"""

from __future__ import annotations

import logging
import threading
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

# PDF 是可选的：装了 pypdf 才启用
PDF_SUFFIXES = {".pdf"}
SUPPORTED_SUFFIXES = {".txt", ".md", ".docx"} | PDF_SUFFIXES
_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030")
_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

PDF_HINT = (
    "读取 PDF 需要安装可选依赖：pip install pypdf\n"
    "如果不想安装，可以先用 Word 或在线工具把 PDF 另存为 .docx / .txt。"
)


class PDFUnavailableError(RuntimeError):
    """没有安装 pypdf，但遇到了 PDF 文件。"""


def pdf_available() -> bool:
    """当前环境是否支持读取 PDF。"""
    try:
        import pypdf  # noqa: F401
    except ImportError:
        return False
    return True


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
        text = "".join(node.text or "" for node in paragraph.iter(f"{_WORD_NS}t")).strip()
        if text:
            paragraphs.append(text)
    return "\n\n".join(paragraphs)


_PDF_LOGGER = "pypdf"
_PDF_LOG_LOCK = threading.Lock()


@contextmanager
def _quiet_pdf_logs() -> Iterator[None]:
    """临时压掉 pypdf 自己的 WARNING。

    坏 PDF 我们已经抛 ``ValueError`` 把原因带出去了，pypdf 内部再往 stderr
    打一行「EOF marker not found」属于重复噪声，而且会插在 CLI 或测试输出
    中间，看起来像是程序出错。这里只在读取期间降级，读完立刻还原，
    不影响调用方自己对 pypdf 日志的配置。
    """
    logger = logging.getLogger(_PDF_LOGGER)
    # 日志级别是进程级全局状态：并发解析 PDF 时如果两个线程交错地
    # setLevel/restore，后结束的线程会把前一个线程保存的 ERROR 写回去，
    # 从此把 pypdf 的 WARNING 永久吞掉。串行化这段短暂的状态切换。
    with _PDF_LOG_LOCK:
        previous = logger.level
        logger.setLevel(logging.ERROR)
        try:
            yield
        finally:
            logger.setLevel(previous)


def _read_pdf(path: Path) -> str:
    """用 pypdf 抽取 PDF 文本。

    扫描件（图片型 PDF）没有文字层，抽出来是空的——这种情况会在
    ``load_documents`` 里因为空文本被跳过，并提示用户需要 OCR。
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise PDFUnavailableError(PDF_HINT) from exc

    with _quiet_pdf_logs():
        try:
            reader = PdfReader(str(path))
        except Exception as exc:  # pypdf 的异常类型不统一，统一包一层
            raise ValueError(f"无法解析 PDF：{path.name}（{exc}）") from exc

        pages: list[str] = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                # 单页失败不影响其它页
                pages.append("")
    return "\n\n".join(page.strip() for page in pages if page.strip())


def load_document(path: Path) -> Document:
    """加载单个文档。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".docx":
        text = _read_docx(path)
    elif suffix in PDF_SUFFIXES:
        text = _read_pdf(path)
    else:
        text = _decode(path.read_bytes())
    return Document(name=path.name, text=text)


_SKIPPED: list[str] = []
_SKIPPED_LOCK = threading.Lock()
# 每个线程最近一次加载的跳过列表。并发加载（例如同时构造多个引擎）时
# 各自的结果互不覆盖；其它线程/调用方仍可通过全局最近一次结果读取。
_SKIPPED_LOCAL = threading.local()


def _publish_skipped(skipped: list[str]) -> None:
    """原子替换全局最近一次结果，并固定当前线程的独立结果。"""
    global _SKIPPED
    _SKIPPED_LOCAL.skipped = skipped
    with _SKIPPED_LOCK:
        _SKIPPED = list(skipped)


def load_documents(root: str | Path) -> list[Document]:
    """递归加载目录下所有受支持的文档；也接受单个文件路径。

    单个文件损坏不会中断整体加载：跳过它并记入 ``skipped_documents()``，
    由调用方决定是否提示。知识库里混进一个坏文件不该让整个服务起不来。
    """
    root = Path(root)
    if root.is_file():
        return [load_document(root)]
    if not root.exists():
        raise FileNotFoundError(f"文档目录不存在：{root}")

    skipped: list[str] = []
    documents: list[Document] = []
    empty_pdfs: list[str] = []
    try:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            if path.name.lower().startswith("readme"):
                continue
            try:
                document = load_document(path)
            except PDFUnavailableError:
                # 缺少可选依赖是环境问题，必须让用户知道而不是静默跳过
                raise
            except (ValueError, OSError, zipfile.BadZipFile) as exc:
                reason = str(exc).replace(f"{path.name}（", "（")
                skipped.append(f"{path.name} {reason}")
                continue
            if document.text.strip():
                documents.append(document)
            elif path.suffix.lower() in PDF_SUFFIXES:
                empty_pdfs.append(path.name)

        if not documents and empty_pdfs:
            raise ValueError(
                f"这些 PDF 没有抽取到文字（很可能是扫描件，需要 OCR）：{'、'.join(empty_pdfs[:3])}"
            )
        return documents
    finally:
        # 即使中途抛错（缺 PDF 依赖、全是扫描件），本轮已收集的跳过信息
        # 仍然要发布，且不能与并发加载的另一个线程混在一个列表里。
        _publish_skipped(skipped)


def skipped_documents() -> list[str]:
    """返回上一次 load_documents 跳过的问题文件。"""
    own = getattr(_SKIPPED_LOCAL, "skipped", None)
    if own is not None:
        return list(own)
    with _SKIPPED_LOCK:
        return list(_SKIPPED)

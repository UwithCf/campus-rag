"""文本切分：按段落和句子切分，避免把一条规则拦腰截断。"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_END = "。！？!?；;"
_WHITESPACE = re.compile(r"[ \t\u3000]+")
_BLANK_LINES = re.compile(r"\n{3,}")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_HEADING_MAX_LEN = 30


@dataclass(frozen=True)
class Chunk:
    """一个可被检索的最小文本单元。"""

    text: str
    source: str
    index: int


def normalize(text: str) -> str:
    """统一换行与空白，减少格式噪声。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE.sub(" ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def split_paragraphs(text: str) -> list[str]:
    """按空行切分段落。"""
    return [part.strip() for part in _PARAGRAPH_BREAK.split(text) if part.strip()]


def split_sentences(text: str) -> list[str]:
    """按中英文句末标点和换行切句。"""
    sentences: list[str] = []
    buffer = ""
    for char in text:
        buffer += char
        if char in _SENTENCE_END or char == "\n":
            if buffer.strip():
                sentences.append(buffer.strip())
            buffer = ""
    if buffer.strip():
        sentences.append(buffer.strip())
    return sentences


def _is_heading(paragraph: str) -> bool:
    """短且没有句末标点的段落，视为章节标题。"""
    return len(paragraph) <= _HEADING_MAX_LEN and not paragraph.endswith(tuple(_SENTENCE_END))


def _merge_headings(paragraphs: list[str]) -> list[str]:
    """把标题并入紧随其后的正文，避免产生只有标题的碎片。"""
    merged: list[str] = []
    pending = ""
    for paragraph in paragraphs:
        if _is_heading(paragraph):
            pending = f"{pending}\n{paragraph}".strip() if pending else paragraph
            continue
        if pending:
            paragraph = f"{pending}\n{paragraph}"
            pending = ""
        merged.append(paragraph)
    if pending:
        merged.append(pending)
    return merged


def _validate_window(size: int, overlap: int) -> None:
    """校验切片窗口参数。

    ``_chunk_paragraph`` 也可以被单独调用（测试、脚本里直接切一段），
    所以两个入口共用同一份校验，避免出现"内部函数不设防"的漏洞。
    """
    if size <= 0:
        raise ValueError("size 必须大于 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap 必须满足 0 <= overlap < size")


def _chunk_paragraph(paragraph: str, size: int, overlap: int) -> list[str]:
    """把单个段落按句子打包成不超过 ``size`` 字的片段。"""
    _validate_window(size, overlap)
    pieces: list[str] = []
    buffer = ""

    for sentence in split_sentences(paragraph):
        if len(sentence) > size:
            # 超长句（例如没有标点的表格行）直接按窗口硬切。
            if buffer:
                pieces.append(buffer)
                buffer = ""
            step = size - overlap
            last = len(sentence) - size
            start = 0
            while True:
                piece = sentence[start : start + size]
                if piece.strip():
                    pieces.append(piece.strip())
                if start >= last:
                    break
                start += step
            continue

        if not buffer:
            buffer = sentence
        elif len(buffer) + len(sentence) + 1 <= size:
            buffer = f"{buffer}\n{sentence}"
        else:
            pieces.append(buffer)
            tail = buffer[-overlap:] if overlap else ""
            buffer = tail + sentence
            if len(buffer) > size:
                buffer = buffer[-size:]

    if buffer:
        pieces.append(buffer)
    return pieces


def chunk_text(
    text: str,
    source: str,
    size: int = 300,
    overlap: int = 60,
) -> list[Chunk]:
    """把长文本切成不超过 ``size`` 字的片段，相邻片段保留 ``overlap`` 字重叠。

    先按空行分段、把章节标题并入正文，再在段落内部按句子打包。
    这样一条规定不会被拆到两个片段里，检索结果更完整。
    """
    _validate_window(size, overlap)

    text = normalize(text)
    if not text:
        return []

    pieces: list[str] = []
    for paragraph in _merge_headings(split_paragraphs(text)):
        pieces.extend(_chunk_paragraph(paragraph, size, overlap))

    return [
        Chunk(text=piece.strip(), source=source, index=index)
        for index, piece in enumerate(pieces)
        if piece.strip()
    ]

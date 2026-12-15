"""检索内核：加载文档 → 切分 → 建立 BM25 索引 → 检索。"""

from __future__ import annotations

from pathlib import Path

from .bm25 import BM25, SearchResult, tokenize
from .chunker import Chunk, chunk_text
from .document import Document, load_documents, skipped_documents


class SearchEngine:
    """校园知识库检索引擎。"""

    mode = "bm25"

    def __init__(
        self,
        data_dir: str | Path,
        chunk_size: int = 300,
        overlap: int = 60,
    ) -> None:
        self.documents: list[Document] = load_documents(data_dir)
        # 保存本实例加载时的跳过列表：并发构造多个引擎时互不覆盖。
        self.skipped: list[str] = skipped_documents()
        if not self.documents:
            raise ValueError(f"在 {data_dir} 下没有找到可用的 .txt / .md / .docx 文档")

        chunks: list[Chunk] = []
        for document in self.documents:
            chunks.extend(
                chunk_text(
                    document.text,
                    source=document.name,
                    size=chunk_size,
                    overlap=overlap,
                )
            )
        if not chunks:
            raise ValueError("文档内容为空，无法建立索引")

        self.chunks: list[Chunk] = chunks
        self.bm25 = BM25([tokenize(chunk.text) for chunk in chunks])

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        """检索与问题最相关的片段。"""
        results: list[SearchResult] = []
        for index, score in self.bm25.top_k(query, k=top_k):
            chunk = self.chunks[index]
            results.append(
                SearchResult(
                    text=chunk.text,
                    source=chunk.source,
                    index=chunk.index,
                    score=score,
                    raw_score=score,
                )
            )
        return results

    def bm25_scores(self, query: str, top_k: int = 3) -> list[float]:
        """返回按名次降序的 BM25 原始分，供置信度评估使用。"""
        return [score for _, score in self.bm25.top_k(query, k=top_k)]

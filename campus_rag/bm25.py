"""BM25 检索算法，以及面向中文的轻量分词（零第三方依赖）。"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """英文/数字按词切分；中文同时保留单字和相邻二字组合。

    中文没有空格，直接按字切会让 "奖学金" 和 "奖学" 失去联系；
    只用 bigram 又会让 "挂科" 这类词在长句里难以对齐。
    单字 + bigram 的组合简单、无需词典，召回效果已经够用。
    """
    tokens: list[str] = []
    for match in _TOKEN_PATTERN.finditer(text.lower()):
        piece = match.group(0)
        if piece[0].isascii():
            tokens.append(piece)
            continue
        tokens.extend(piece)
        tokens.extend(piece[i : i + 2] for i in range(len(piece) - 1))
    return tokens


@dataclass(frozen=True)
class SearchResult:
    """一条检索结果。

    ``score`` 是该检索引擎自己的打分（BM25 的原始分，或 RRF 的融合分）；
    ``raw_score`` 保留 BM25 的原始分。混合检索的融合分只反映名次，
    无法用来判断"资料够不够回答"，所以置信度评估需要这个字段。
    """

    text: str
    source: str
    index: int
    score: float
    raw_score: float | None = None


class BM25:
    """Okapi BM25 的经典实现。"""

    def __init__(
        self,
        corpus: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not corpus:
            raise ValueError("语料不能为空")
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_lengths = [len(document) for document in corpus]
        self.avg_length = sum(self.doc_lengths) / self.corpus_size
        if self.avg_length == 0:
            raise ValueError("所有文档均为空")

        self.term_freqs = [Counter(document) for document in corpus]

        doc_freq: Counter[str] = Counter()
        for term_freq in self.term_freqs:
            doc_freq.update(term_freq.keys())
        self.idf = {
            term: math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    def score(self, query_tokens: list[str], doc_index: int) -> float:
        """计算一条查询与某篇文档的 BM25 得分。"""
        term_freq = self.term_freqs[doc_index]
        length = self.doc_lengths[doc_index]
        score = 0.0
        for term in query_tokens:
            freq = term_freq.get(term)
            if not freq:
                continue
            denominator = (
                freq + self.k1 * (1 - self.b + self.b * length / self.avg_length)
            )
            score += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / denominator
        return score

    def top_k(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        """返回得分最高的 ``k`` 篇文档及其得分。"""
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scored = [
            (index, self.score(query_tokens, index))
            for index in range(self.corpus_size)
        ]
        scored = [(index, score) for index, score in scored if score > 0]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]

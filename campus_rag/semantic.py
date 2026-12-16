"""零依赖潜在语义检索（LSA）：TF-IDF + 幂迭代 SVD。

BM25 依赖字面词项匹配，问“挂科”不一定能召回写“不及格”的条款。
LSA 把词项映射到低维语义空间，能补上一部分近义、共现关系。

这里不引入 numpy，也不下载预训练模型：用幂迭代求 TF-IDF 矩阵的
前若干个右奇异向量，语料规模在几千个片段以内时速度可以接受。
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import random
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .bm25 import tokenize

_EPSILON = 1e-9


@dataclass(frozen=True)
class LSAConfig:
    """LSA 索引参数。"""

    dimensions: int = 12
    iterations: int = 12
    seed: int = 20261207
    max_features: int = 20000
    min_df: int = 1


def _normalize(vector: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(value * value for value in vector.values()))
    if norm < _EPSILON:
        return {}
    return {term: value / norm for term, value in vector.items()}


def _orthogonalize(vector: list[float], basis: list[list[float]]) -> list[float]:
    """Gram-Schmidt：去掉已经求出的语义方向，避免重复收敛。"""
    for previous in basis:
        dot = sum(a * b for a, b in zip(vector, previous, strict=True))
        if dot:
            vector = [a - dot * b for a, b in zip(vector, previous, strict=True)]
    return vector


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


class LSAIndex:
    """在片段集合上建立潜在语义索引。"""

    def __init__(
        self,
        texts: list[str],
        config: LSAConfig | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.config = config or LSAConfig()
        self.texts = texts
        self.basis: list[list[float]] = []
        self.embeddings: list[list[float]] = []
        self.embedding_norms: list[float] = []
        self.idf: dict[str, float] = {}
        self.position: dict[str, int] = {}
        # True 表示本次命中磁盘缓存，没有重算
        self.from_cache = False
        if cache_dir is not None and self._load_cache(Path(cache_dir)):
            return
        self._build()
        if cache_dir is not None:
            self._save_cache(Path(cache_dir))

    def _cache_key(self) -> str:
        """缓存键覆盖所有会影响结果的输入。

        只对文本和配置做哈希，不包含路径：同一份内容换个目录不必重建。
        """
        digest = hashlib.sha256()
        for text in self.texts:
            digest.update(text.encode("utf-8"))
            digest.update(b"\x00")
        config = self.config
        digest.update(
            f"|{config.dimensions}|{config.iterations}|{config.seed}"
            f"|{config.max_features}|{config.min_df}|{__version__}".encode()
        )
        return digest.hexdigest()[:32]

    def _cache_path(self, cache_dir: Path) -> Path:
        return cache_dir / f"lsa-{self._cache_key()}.json"

    def _load_cache(self, cache_dir: Path) -> bool:
        path = self._cache_path(cache_dir)
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, ValueError):
            return False
        try:
            self.position = {term: int(i) for term, i in data["position"].items()}
            self.idf = {term: float(v) for term, v in data["idf"].items()}
            self.basis = [[float(x) for x in row] for row in data["basis"]]
            self.embeddings = [[float(x) for x in row] for row in data["embeddings"]]
            self.embedding_norms = [float(x) for x in data["embedding_norms"]]
        except (KeyError, TypeError, ValueError):
            return False
        # 片段数变了说明缓存和当前语料对不上（哈希碰撞或文件被改）
        if len(self.embeddings) != len(self.texts):
            return False
        self.from_cache = True
        return True

    def _save_cache(self, cache_dir: Path) -> None:
        """尽力写缓存；失败不影响检索，只是下次仍然重建。"""
        path = self._cache_path(cache_dir)
        payload = {
            "version": __version__,
            "position": self.position,
            "idf": self.idf,
            "basis": self.basis,
            "embeddings": self.embeddings,
            "embedding_norms": self.embedding_norms,
        }
        temporary: Path | None = None
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            # 先写临时文件再替换，避免并发读到写了一半的 JSON
            # 临时文件名必须唯一：多个进程同时构建同一缓存时，固定的
            # xxx.json.tmp 会互相覆盖/提前 replace，导致缓存内容损坏。
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=cache_dir,
                prefix=f"{path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                json.dump(payload, handle, ensure_ascii=False)
            temporary.replace(path)
        except OSError:
            pass
        finally:
            if temporary is not None:
                with contextlib.suppress(OSError):
                    temporary.unlink(missing_ok=True)

    def _build(self) -> None:
        tokenized = [tokenize(text) for text in self.texts]
        if not tokenized:
            return

        doc_freq: Counter[str] = Counter()
        for tokens in tokenized:
            doc_freq.update(set(tokens))

        # 词项顺序必须与进程无关：它决定 position 映射，进而决定随机投影向量
        # 落在哪一维。Counter 的迭代顺序受 PYTHONHASHSEED 影响，直接用会让
        # 同一个 seed 在不同进程里训练出不同的语义空间，检索排序不可复现。
        terms = sorted(
            (term for term, freq in doc_freq.items() if freq >= self.config.min_df),
            key=lambda term: (-doc_freq[term], term),
        )
        if len(terms) > self.config.max_features:
            terms = terms[: self.config.max_features]

        total_docs = len(tokenized)
        self.idf = {term: math.log((1 + total_docs) / (1 + doc_freq[term])) + 1.0 for term in terms}
        self.position = {term: index for index, term in enumerate(terms)}

        documents: list[dict[str, float]] = []
        for tokens in tokenized:
            counts = Counter(tokens)
            vector = {
                term: (1.0 + math.log(count)) * self.idf[term]
                for term, count in counts.items()
                if term in self.idf
            }
            documents.append(_normalize(vector))

        non_empty = sum(1 for document in documents if document)
        if non_empty < 2 or len(self.position) < 2:
            self.embeddings = [[] for _ in self.texts]
            self.embedding_norms = [0.0 for _ in self.texts]
            return

        dimensions = min(
            self.config.dimensions,
            non_empty - 1,
            len(self.position) - 1,
        )
        dimensions = max(1, dimensions)

        rng = random.Random(self.config.seed)
        size = len(self.position)
        basis: list[list[float]] = []

        for _ in range(dimensions):
            vector = [rng.gauss(0.0, 1.0) for _ in range(size)]
            vector = _orthogonalize(vector, basis)
            norm = _norm(vector)
            if norm < _EPSILON:
                continue
            vector = [value / norm for value in vector]

            for _ in range(self.config.iterations):
                # u = A v
                projected = [
                    sum(weight * vector[self.position[term]] for term, weight in document.items())
                    for document in documents
                ]
                # w = A^T u
                updated = [0.0] * size
                for document, value in zip(documents, projected, strict=True):
                    if not value:
                        continue
                    for term, weight in document.items():
                        updated[self.position[term]] += weight * value

                updated = _orthogonalize(updated, basis)
                norm = _norm(updated)
                if norm < _EPSILON:
                    break
                vector = [value / norm for value in updated]

            projected = [
                sum(weight * vector[self.position[term]] for term, weight in document.items())
                for document in documents
            ]
            if _norm(projected) < _EPSILON:
                continue
            basis.append(vector)

        self.basis = basis
        self.embeddings = [
            [
                sum(
                    weight * basis[component][self.position[term]]
                    for term, weight in document.items()
                )
                for component in range(len(basis))
            ]
            for document in documents
        ]
        # 片段向量在索引生命周期内不变，范数只算一次；检索时省掉 O(语料×维度) 的重复开方。
        self.embedding_norms = [_norm(embedding) for embedding in self.embeddings]

    def _query_vector(self, query: str) -> list[float]:
        counts = Counter(tokenize(query))
        weighted = {
            term: (1.0 + math.log(count)) * self.idf[term]
            for term, count in counts.items()
            if term in self.idf
        }
        normalized = _normalize(weighted)
        if not normalized:
            return []
        return [
            sum(
                weight * self.basis[component][self.position[term]]
                for term, weight in normalized.items()
            )
            for component in range(len(self.basis))
        ]

    def scores(self, query: str) -> list[float]:
        """返回查询与每个片段的余弦相似度。"""
        if not self.basis:
            return [0.0] * len(self.texts)

        query_vector = self._query_vector(query)
        if not query_vector:
            return [0.0] * len(self.texts)
        query_norm = _norm(query_vector)
        if query_norm < _EPSILON:
            return [0.0] * len(self.texts)

        results: list[float] = []
        for embedding, embedding_norm in zip(self.embeddings, self.embedding_norms, strict=True):
            if not embedding or embedding_norm < _EPSILON:
                results.append(0.0)
                continue
            similarity = sum(a * b for a, b in zip(query_vector, embedding, strict=True)) / (
                query_norm * embedding_norm
            )
            results.append(similarity)
        return results

    def search(self, query: str, top_k: int = 3) -> list[tuple[int, float]]:
        """返回语义最相近的片段下标与得分。"""
        if top_k <= 0:
            return []
        scores = self.scores(query)
        ranked = [(index, score) for index, score in enumerate(scores) if score > 0]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:top_k]

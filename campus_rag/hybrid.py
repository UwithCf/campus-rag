"""混合检索：BM25 字面召回 + LSA 语义召回，用 RRF 融合。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .bm25 import SearchResult
from .engine import SearchEngine
from .semantic import LSAIndex, LSAConfig

SCORE_SCALE = 1000.0


@dataclass(frozen=True)
class HybridConfig:
    """融合参数。"""

    rrf_k: int = 60
    bm25_weight: float = 1.0
    lsa_weight: float = 1.0
    candidate_multiplier: int = 5
    min_candidates: int = 20


def rrf_fuse(
    rankings: list[list[int]],
    weights: list[float] | None = None,
    k: int = 60,
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion：只依赖排名，不需要校准两路分数量纲。"""
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("rankings 与 weights 数量必须一致")
    if k <= 0:
        raise ValueError("k 必须大于 0")

    scores: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridSearchEngine:
    """在现有 BM25 引擎外再挂一层 LSA 语义召回。"""

    mode = "hybrid"

    def __init__(
        self,
        engine: SearchEngine,
        lsa_config: LSAConfig | None = None,
        config: HybridConfig | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.base = engine
        self.documents = engine.documents
        self.chunks = engine.chunks
        self.bm25 = engine.bm25
        self.lsa = LSAIndex(
            [chunk.text for chunk in engine.chunks],
            lsa_config,
            cache_dir=cache_dir,
        )
        self.config = config or HybridConfig()

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        """先各取一批候选，再按 RRF 融合，返回统一的结果结构。"""
        if top_k <= 0:
            return []

        candidates = max(
            top_k * self.config.candidate_multiplier,
            self.config.min_candidates,
        )
        bm25_ranking = [
            index for index, _ in self.bm25.top_k(query, k=candidates)
        ]
        lsa_ranking = [
            index for index, _ in self.lsa.search(query, top_k=candidates)
        ]
        if not bm25_ranking and not lsa_ranking:
            return []

        fused = rrf_fuse(
            [bm25_ranking, lsa_ranking],
            weights=[self.config.bm25_weight, self.config.lsa_weight],
            k=self.config.rrf_k,
        )
        # 融合分只反映名次，原始 BM25 分留给置信度评估
        bm25_scores = dict(self.bm25.top_k(query, k=candidates))

        results: list[SearchResult] = []
        for index, score in fused[:top_k]:
            chunk = self.chunks[index]
            results.append(
                SearchResult(
                    text=chunk.text,
                    source=chunk.source,
                    index=chunk.index,
                    score=score * SCORE_SCALE,
                    raw_score=bm25_scores.get(index),
                )
            )
        return results

    def bm25_scores(self, query: str, top_k: int = 3) -> list[float]:
        """返回按名次降序的 BM25 原始分，供置信度评估使用。"""
        return [score for _, score in self.bm25.top_k(query, k=top_k)]

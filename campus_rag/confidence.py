"""检索置信度评估：判断"这个问题我们答得上来吗"。

混合检索用 RRF 融合，而 RRF 只依赖名次：

    任意片段在 BM25 和 LSA 两路都排第一时，得分恒为 2/(k+1)*1000 ≈ 32.787

也就是说**融合分数反映名次、不反映相关性**。拿它当阈值，会发现"图书馆
几点关门"（语料里根本没有图书馆）和"请假三天谁批"得分一样高。因此判断
能否回答必须回到 BM25 的绝对分数，并配合词项覆盖情况。

这里没有用一个魔法阈值解决问题——实测单一信号都分不开：

    实义 bigram 覆盖率：库外最高 60%，库内最低 14%
    BM25 原始分数     ：库外最高 13.07，库内最低 7.01

两者区间都重叠。下面采用组合判定，把"明确答不上来"和"可能答不上来"
分开：前者直接拒答，后者在 Prompt 里告知模型资料可能不足，让它倾向于
回答"无法确定"。误判方向可控——宁可少答，不要编造。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .bm25 import BM25, tokenize


class Confidence(str, Enum):
    """检索结果对问题的支撑程度。"""

    HIGH = "high"
    LOW = "low"
    NONE = "none"

    @property
    def label(self) -> str:
        return {
            "high": "资料充分",
            "low": "资料可能不足",
            "none": "资料不足",
        }[self.value]


@dataclass(frozen=True)
class ConfidenceReport:
    """一次置信度评估的结果与依据。"""

    level: Confidence
    score: float
    coverage: float
    gap: float
    reason: str = ""


# 判定阈值。
#
# MIN_SCORE 不能是固定值：BM25 的 IDF 随语料规模变化，语料越小分数越低。
# 同样的"100% 命中"，单文档语料只有 1.44 分，1400 片段的语料能到 30 分。
# 所以下限按语料规模缩放，再与经验下界取较松的一侧——宁可多答一次，
# 也不要因为语料小而把所有问题都拒掉。
MIN_SCORE = 6.0
MIN_COVERAGE = 0.34
MIN_GAP = 0.5
# 语料规模基准：低于这个片段数时按比例放松分数下限
REFERENCE_CORPUS_SIZE = 200


def _score_floor(corpus_size: int) -> float:
    """按语料规模放宽绝对分数下限。"""
    if corpus_size >= REFERENCE_CORPUS_SIZE:
        return MIN_SCORE
    scale = max(corpus_size, 1) / REFERENCE_CORPUS_SIZE
    # 平方根让缩放不至于过猛：小语料放宽，但不会把 0 分也放过
    floor = MIN_SCORE * (scale**0.5)
    # 完全的覆盖率仍要求一个最低分，避免纯噪声
    return max(floor, 1.0)


# 疑问、语气、连接类虚词。它们几乎在任何语料里都能命中，用来判断
# "问题是否落在语料范围内"只会抬高覆盖率、掩盖真正的未登录实义词。
_STOP_BIGRAMS = frozenset(
    """
    怎么 么样 什么 哪些 哪个 哪里 多少 多久 是否 能否 可以 能够 需要 应该
    如果 那么 这个 那个 这些 那些 我们 你们 他们 自己 以及 或者 但是 因为
    所以 然后 而且 并且 关于 对于 按照 根据 通过 进行 请问 一下 时候 现在
    """.split()
)


def _content_bigrams(query: str) -> list[str]:
    """取出查询里的实义二字词，用来判断问题是否落在语料词汇范围内。

    只保留中日韩汉字的 bigram，并剔除疑问/语气类虚词：单字太容易命中
    （"的""不"），英文数字多为专有名词，虚词则会让"怎么申请入党"这种
    库外问题看起来覆盖率很高。
    """
    seen: list[str] = []
    for token in tokenize(query):
        if len(token) != 2:
            continue
        if not all("\u4e00" <= char <= "\u9fff" for char in token):
            continue
        if token in _STOP_BIGRAMS:
            continue
        if token not in seen:
            seen.append(token)
    return seen


def assess(
    query: str,
    bm25: BM25,
    scores: list[float],
) -> ConfidenceReport:
    """评估检索结果对问题的支撑程度。

    ``scores`` 是按名次降序排列的 BM25 原始分数（不是 RRF 融合分）。
    """
    bigrams = _content_bigrams(query)
    known = [term for term in bigrams if term in bm25.idf]
    coverage = len(known) / len(bigrams) if bigrams else 1.0

    if not scores:
        return ConfidenceReport(
            level=Confidence.NONE,
            score=0.0,
            coverage=coverage,
            gap=0.0,
            reason="没有任何片段命中问题中的关键词",
        )

    top = scores[0]
    gap = top - scores[1] if len(scores) > 1 else top
    floor = _score_floor(getattr(bm25, "corpus_size", REFERENCE_CORPUS_SIZE))

    if top < floor:
        return ConfidenceReport(
            level=Confidence.NONE,
            score=top,
            coverage=coverage,
            gap=gap,
            reason=f"最高分 {top:.2f} 低于下限 {floor:.2f}，命中词项过少",
        )

    # 有实义词完全不在语料里，且没有拉开分数差距：多半问的是资料外的事。
    if bigrams and not known:
        return ConfidenceReport(
            level=Confidence.NONE,
            score=top,
            coverage=coverage,
            gap=gap,
            reason="问题中的实义词都不在资料里",
        )

    weak = coverage < MIN_COVERAGE or gap < MIN_GAP
    if weak:
        return ConfidenceReport(
            level=Confidence.LOW,
            score=top,
            coverage=coverage,
            gap=gap,
            reason=f"覆盖率 {coverage:.0%}、分差 {gap:.2f} 偏低，资料可能不充分",
        )

    return ConfidenceReport(
        level=Confidence.HIGH,
        score=top,
        coverage=coverage,
        gap=gap,
        reason="",
    )


def assess_results(
    query: str,
    bm25: BM25,
    raw_scores: list[float],
) -> ConfidenceReport:
    """对已经检索到的原始分数做评估，``raw_scores`` 需按名次降序。"""
    return assess(query, bm25, list(raw_scores))

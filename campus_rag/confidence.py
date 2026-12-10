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
    [
        "怎么",
        "么样",
        "什么",
        "哪些",
        "哪个",
        "哪里",
        "多少",
        "多久",
        "是否",
        "能否",
        "可以",
        "能够",
        "需要",
        "应该",
        "如果",
        "那么",
        "这个",
        "那个",
        "这些",
        "那些",
        "我们",
        "你们",
        "他们",
        "自己",
        "以及",
        "或者",
        "但是",
        "因为",
        "所以",
        "然后",
        "而且",
        "并且",
        "关于",
        "对于",
        "按照",
        "根据",
        "通过",
        "进行",
        "请问",
        "一下",
        "时候",
        "现在",
    ]
)


def _content_bigrams(query: str, idf: dict[str, float] | None = None) -> list[str]:
    """取出查询里**值得纳入覆盖率计算**的二字词。

    难点在于 bigram 分词会产生大量跨词碎片："我上学期挂了两门" 会切出
    ``我上``、``期挂``、``了两``、``在还``……这些既不是真实词，也不该
    出现在分母里——它们会凭空把覆盖率压到 14%，让本该答上来的问题被判
    成"资料不足"。

    这里用一条简单而可靠的判据：**只保留在语料里出现过的 bigram**。
    真实词（``请假``、``毕业``）必然在语料里存在；跨词碎片绝大多数不会。
    代价是"完全没出现过的真词"会被排除，但那类词本来也该由绝对分数
    和未登录词规则来兜底。

    没有提供 idf 时退化为只按汉字和虚词过滤（供单独测试使用）。
    """
    seen: list[str] = []
    for token in tokenize(query):
        if len(token) != 2:
            continue
        if not all("\u4e00" <= char <= "\u9fff" for char in token):
            continue
        if token in _STOP_BIGRAMS:
            continue
        if idf is not None and token not in idf:
            # 语料里没有的词项：多半是跨词碎片，不计入分母
            continue
        if token not in seen:
            seen.append(token)
    return seen


# 以这些虚字开头/结尾的 bigram 基本都是跨词碎片
_FRAGMENT_CHARS = frozenset(
    "的了吗呢吧啊么和与及在有是被把让给就都还也又而且我你他她它们这那个什怎哪多少能可要会想"
)


def _looks_like_content_word(token: str) -> bool:
    """判断一个未登录的二字词是否"像是真词"。

    bigram 分词把 ``我上学期`` 切成 ``我上``/``上学``/``学期``，其中
    ``我上`` 只是拼接副产物。真词与碎片很难靠形态彻底区分，但有一个
    稳定的间接信号：**碎片几乎总有一侧是虚字**（``我上`` 的"我"、
    ``能顺`` 的"能"、``拿吗`` 的"吗"）。

    含虚字的直接排除。宁可漏判几个真词（覆盖率偏高、偏向作答），也不要
    因为碎片太多把正常问题压成"资料不足"——误拒比误答更难被发现。
    """
    if len(token) != 2:
        return False
    return not (set(token) & _FRAGMENT_CHARS)


def assess(
    query: str,
    bm25: BM25,
    scores: list[float],
) -> ConfidenceReport:
    """评估检索结果对问题的支撑程度。

    ``scores`` 是按名次降序排列的 BM25 原始分数（不是 RRF 融合分）。

    覆盖率只用**语料中真实存在的实义二字词**衡量，不用"未命中数 / 总数"：
    bigram 分词会把长问句切出一堆跨词碎片（``我上``、``能顺``、``拿吗``），
    把它们放进分母会让"我上学期挂了两门……"这种完全能答的问题覆盖率掉到
    14%，被判成资料不足。碎片不是"没答上来的证据"，只是分词的副产物。

    因此判定改为两条互补的信号：

    1. **命中实义词的数量**：至少要有一个在语料中出现过的实义二字词，
       否则问题不在资料范围内（配合绝对分数下限）。
    2. **分差 gap**：最高分与次高的差距。差距极小说明只是擦边命中。
    """
    idf = bm25.idf
    known = _content_bigrams(query, idf=idf)
    unknown = [token for token in _content_bigrams(query) if token not in idf]
    # 覆盖率 = 命中实义词 / (命中实义词 + 高区分度的未登录词)。
    # 只把 IDF 意义上"够具体"的未登录词计入分母，跨词碎片（多数在语料里
    # 根本没出现过，也无从谈 IDF）不应被当成"没答上来的证据"。
    content_unknown = [token for token in unknown if _looks_like_content_word(token)]
    total = len(known) + len(content_unknown)
    coverage = len(known) / total if total else 1.0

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

    # 有实义词、但一个都不在语料里：多半问的是资料外的事
    if unknown and not known:
        return ConfidenceReport(
            level=Confidence.NONE,
            score=top,
            coverage=coverage,
            gap=gap,
            reason="问题中的实义词都不在资料里",
        )

    # 分差过小说明只是擦边命中
    if gap < MIN_GAP:
        return ConfidenceReport(
            level=Confidence.LOW,
            score=top,
            coverage=coverage,
            gap=gap,
            reason=f"分差 {gap:.2f} 偏低，命中内容与问题可能不对应",
        )

    # 有未登录的实义真词、且**一个命中的实义词都没有**：完全答不上来。
    # 门槛刻意设得很高：词面信号无法可靠区分库内库外，判 NONE 只在
    # "确实没有任何实义词落在语料里"时才下，避免误伤真实提问。
    if content_unknown and not known:
        return ConfidenceReport(
            level=Confidence.NONE,
            score=top,
            coverage=coverage,
            gap=gap,
            reason=f"问题中的「{'、'.join(content_unknown[:2])}」等实义词都不在资料里",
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

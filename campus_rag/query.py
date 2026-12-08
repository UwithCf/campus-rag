"""查询改写：把口语化问法补成校园文档里的正式表述。

BM25 依赖字面匹配，LSA 只能补上一部分共现关系。学生提问时常说
“挂科”“换专业”“学位证”，而手册里写的是“不及格”“转专业”
“学士学位”。这里维护一份小而可控的校园同义词表，在检索前把
正式表述追加到原问题后面。

改写只做“追加”，不删除原问题，因此不会改变原始语义；命中多个
词条时最多追加 6 个词，避免长问题被扩写噪声淹没。
"""

from __future__ import annotations

from .bm25 import SearchResult
from .engine import SearchEngine

DEFAULT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "挂科": ("不及格", "补考", "重修"),
    "挂过": ("不及格", "补考", "重修"),
    "没过": ("不及格", "补考", "重修"),
    "换专业": ("转专业",),
    "转系": ("转专业",),
    "学位证": ("学士学位",),
    "毕业证": ("毕业证书",),
    "申诉": ("复查", "异议"),
    "复核": ("复查",),
    "网上": ("在线",),
    "线上": ("在线",),
    "电磁炉": ("大功率电器",),
    "热得快": ("大功率电器",),
    "违章电器": ("大功率电器",),
    "交不起学费": ("家庭经济困难", "助学贷款", "勤工助学"),
    "学费不够": ("家庭经济困难", "助学贷款"),
    "借教室": ("教室借用",),
    "教室申请": ("教室借用",),
    "查成绩": ("成绩查询",),
    "查分": ("成绩查询",),
    "密码忘了": ("重置密码", "找回"),
    "证件丢了": ("证件遗失", "证明"),
    "四六级": ("英语",),
    "夜不归宿": ("按时归宿",),
    "宿舍卫生": ("值日", "检查评比"),
}

MAX_EXPANSIONS = 6


def expand_terms(
    query: str,
    synonyms: dict[str, tuple[str, ...]] | None = None,
    limit: int = MAX_EXPANSIONS,
) -> list[str]:
    """返回应追加到问题后面的同义表述（去重、保持顺序）。"""
    text = query.strip()
    if not text or limit <= 0:
        return []

    table = DEFAULT_SYNONYMS if synonyms is None else synonyms
    added: list[str] = []
    for phrase, aliases in table.items():
        if phrase not in text:
            continue
        for alias in aliases:
            if alias in text or alias in added:
                continue
            added.append(alias)
            if len(added) >= limit:
                return added
    return added


def expand_query(
    query: str,
    synonyms: dict[str, tuple[str, ...]] | None = None,
    limit: int = MAX_EXPANSIONS,
) -> str:
    """在问题后追加同义词；没有命中时原样返回。"""
    text = query.strip()
    terms = expand_terms(text, synonyms=synonyms, limit=limit)
    if not terms:
        return text
    return " ".join([text, *terms])


class ExpandedSearchEngine:
    """给任意检索器套一层查询改写，保持原有接口不变。"""

    def __init__(
        self,
        engine: SearchEngine,
        synonyms: dict[str, tuple[str, ...]] | None = None,
        limit: int = MAX_EXPANSIONS,
    ) -> None:
        self.base = engine
        self.documents = engine.documents
        self.chunks = engine.chunks
        self.synonyms = DEFAULT_SYNONYMS if synonyms is None else synonyms
        self.limit = limit
        self.mode = f"{getattr(engine, 'mode', 'bm25')}+expand"

    def expand(self, query: str) -> str:
        """暴露实际用于检索的改写结果，便于 Web 展示和调试。"""
        return expand_query(query, synonyms=self.synonyms, limit=self.limit)

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        return self.base.search(self.expand(query), top_k=top_k)


def describe_mode(mode: str) -> tuple[str, str]:
    """把内部模式名转成展示文案与得分标签。"""
    hybrid = mode.startswith("hybrid")
    expanded = mode.endswith("+expand")
    if hybrid:
        label = "BM25 + LSA 混合检索"
        score_label = "融合得分"
    else:
        label = "BM25 检索"
        score_label = "得分"
    if expanded:
        label += " + 查询改写"
    return label, score_label

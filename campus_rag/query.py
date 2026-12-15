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
    "学费交不起": ("家庭经济困难", "助学贷款", "勤工助学"),
    "交不上学费": ("家庭经济困难", "助学贷款", "勤工助学"),
    "没钱交学费": ("家庭经济困难", "助学贷款", "勤工助学"),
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

    def bm25_scores(self, query: str, top_k: int = 3) -> list[float]:
        """透传内层的 BM25 原始分。

        置信度评估需要绝对分数，而改写会把问题变长——这里用**改写后**的
        问题算分，才和实际检索到的内容一致。包装层如果不透传，带
        ``--expand`` 时评估会直接 AttributeError。
        """
        return self.base.bm25_scores(self.expand(query), top_k=top_k)

    @property
    def bm25(self):
        """透传内层 BM25 索引，供置信度评估查询词项覆盖情况。"""
        return self.base.bm25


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


# ---------------------------------------------------------------- 多轮对话

# 指代词：出现这些词时，问题多半缺少主语，需要从上文补。
REFERENTIAL_MARKERS = (
    "这个",
    "这门",
    "这条",
    "上面",
    "前面",
    "刚才",
    "同样",
    "还有呢",
    "然后呢",
)

# 以这些词开头的短句多半是承接上文的追问（“那会开除吗”“那怎么办”）
_LEADING_MARKERS = ("那", "这")
# 超过这个长度的问题通常自带完整主语，不再当作追问补全
REFERENTIAL_MAX_CHARS = 8
# “那个”“这些”是完整的限定词，后面会跟具体名词，属于正常问句而非追问
_COMPLETE_DETERMINERS = ("那个", "那些", "这种", "这些", "那样", "这样", "这么", "那么")


def is_referential(question: str) -> bool:
    """判断问题是否依赖上文（含指代词、或以“呢”收尾的追问）。

    三条规则，命中任一即可：

    1. 以“呢”结尾——中文里最典型的话题追问（“那一周以上呢”）
    2. 含明确的指代词（“这个”“上面”）
    3. **以“那/这”开头、去掉限定词后仍然很短**——“那会开除吗”“那怎么办”
       都是追问。这里不用固定词表：这类组合太多，穷举必然漏（“那会”就漏过）。

    第三条同时检查长度和限定词：“那个教室怎么借用申请”虽然以“那”开头，
    但它自带完整主语，属于正常问题，不能拿去和上文拼接。
    """
    text = question.strip()
    if not text:
        return False
    if text.endswith(("呢", "呢？", "呢?")):
        return True
    if any(marker in text for marker in REFERENTIAL_MARKERS):
        return True
    if text.startswith(_COMPLETE_DETERMINERS):
        return False
    return len(text) <= REFERENTIAL_MAX_CHARS and text.startswith(_LEADING_MARKERS)


class ConversationalSearchEngine:
    """为检索器加上多轮上下文，实现追问。

    追问（“那会开除吗”“那这个呢”）本身缺少主语，直接检索会跑偏。

    这里的做法很保守：**把上一轮的用户原话整体接在本轮追问前面**。
    试过的其他方案都更差——从命中片段里挑“主题词”会挑到跨词碎片
    （“试与”“二章”）或者泛词（“学生”“学校”），按文档频率筛又会在
    两种错误之间摇摆。用户自己的问句才是意图最准确的载体。

    因此这里不做真正的指代消解（那需要语言模型），只保证“追问不会
    脱离上一轮的话题”。追问本身已经足够具体时，原样检索即可。
    """

    def __init__(self, engine: SearchEngine) -> None:
        self.base = engine
        self.documents = engine.documents
        self.chunks = engine.chunks
        self.mode = getattr(engine, "mode", "bm25")
        self.previous_question: str | None = None
        self.previous_results: list[SearchResult] = []
        self.last_resolved: str | None = None
        # 本轮检索实际使用的问题（可能已补全上文）。置信度评估必须用它，
        # 不能用用户原话——此时 previous_question 已经更新成本轮原话，
        # 再调 resolve 会因 "previous_question in text" 而错判为原问题。
        self.last_query: str | None = None

    def fork(self) -> ConversationalSearchEngine:
        """派生一个共享底层索引、但追问状态完全独立的引擎。

        Web 层每个会话持有各自的派生引擎，避免并发用户共用
        ``previous_question`` / ``last_resolved`` 造成串话。底层引擎
        只读，因此共享它是安全的；命令行与单测仍可直接使用本实例。
        """
        return ConversationalSearchEngine(self.base)

    def resolve(self, question: str, previous: str | None = None) -> str:
        """返回实际用于检索的问题（可能是补全后的）。

        ``previous`` 显式给出上一轮原话时用它补全，便于调用方在不改变
        引擎状态的前提下得到与 ``search`` 完全一致的实际查询。
        """
        text = question.strip()
        context = self.previous_question if previous is None else previous
        if not text or not context:
            return text
        if not is_referential(text):
            return text
        # 追问已经提到了上一轮的问题，说明用户自己在补充上下文
        if context in text:
            return text

        context = context.strip()
        # 上一轮本身也是追问时，避免无限叠加：只保留最近两轮
        if len(context) > 40:
            context = context[:40]
        return f"{text} {context}"

    def remember(
        self,
        question: str,
        results: list[SearchResult] | None = None,
    ) -> None:
        """记录本轮问题与命中结果，供下一轮追问使用。

        注意存的是**用户原话**：如果把补全结果存下来，下一轮会把上一轮
        的补全内容当成新问题，上下文会一轮轮膨胀。
        """
        self.previous_question = question.strip()
        if results is not None:
            self.previous_results = list(results)

    def reset(self) -> None:
        """清空上下文，开始一段新对话。"""
        self.previous_question = None
        self.previous_results = []
        self.last_resolved = None
        self.last_query = None

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        resolved = self.resolve(query)
        self.last_query = resolved
        self.last_resolved = resolved if resolved != query.strip() else None
        results = self.base.search(resolved, top_k=top_k)
        self.remember(query, results)
        return results

    def bm25_scores(self, query: str, top_k: int = 3) -> list[float]:
        text = query.strip()
        if self.last_query is not None and text == self.last_query:
            # 调用方传入的已经是本轮实际检索使用的查询，不能再补全一次
            actual = text
        else:
            actual = self.resolve(query)
        return self.base.bm25_scores(actual, top_k=top_k)

    @property
    def bm25(self):
        return self.base.bm25

    def expand(self, query: str) -> str:
        """透传内层改写；没有改写能力时返回补全后的问题。"""
        inner = getattr(self.base, "expand", None)
        resolved = self.resolve(query)
        if callable(inner):
            return inner(resolved)
        return resolved


def stateless_engine(engine: SearchEngine) -> SearchEngine:
    """去掉带会话状态的包装层，保留查询改写等只读语义。

    ``/api/search`` 是独立的单次检索接口，不能读写任何会话的
    ``previous_question`` / ``last_resolved``。``ConversationalSearchEngine``
    只是最外层的会话状态包装，拆掉它后 ``ExpandedSearchEngine`` 的改写
    仍然生效。
    """
    while isinstance(engine, ConversationalSearchEngine):
        engine = engine.base
    return engine

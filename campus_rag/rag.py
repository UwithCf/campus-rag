"""RAG 问答：检索资料 → 拼 Prompt → 调大模型 → 返回答案和引用。"""

from __future__ import annotations

from dataclasses import dataclass

from .bm25 import SearchResult
from .engine import SearchEngine
from .llm import LLMClient

SYSTEM_PROMPT = """你是一个校园知识库问答助手。请严格依据下方资料回答问题，遵守以下规则：
1. 只使用资料中的信息，不要补充资料之外的内容。
2. 如果资料不足以回答问题，请直接回答“根据现有资料无法确定”，不要编造。
3. 回答简洁，先给结论；每个关键结论后面用 [1]、[2] 标注来源，编号必须与资料片段一致。
4. 不要输出“依据：”“参考资料：”之类的标题，也不要整段复述资料原文。
"""

NO_ANSWER = "根据现有资料无法确定。"


@dataclass(frozen=True)
class RAGAnswer:
    """一次 RAG 问答的结果。"""

    answer: str
    sources: list[SearchResult]


def build_messages(question: str, results: list[SearchResult]) -> list[dict[str, str]]:
    """把检索结果拼成带编号的资料块。"""
    blocks = []
    for index, result in enumerate(results, start=1):
        blocks.append(f"[{index}] 来源：{result.source}\n{result.text}")
    context = "\n\n".join(blocks)
    user = f"资料：\n{context}\n\n问题：{question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


class RAGPipeline:
    """检索增强生成流水线。"""

    def __init__(self, engine: SearchEngine, llm: LLMClient) -> None:
        self.engine = engine
        self.llm = llm

    def answer(self, question: str, top_k: int = 3) -> RAGAnswer:
        """先检索，再让大模型基于检索结果作答。"""
        results = self.engine.search(question, top_k=top_k)
        if not results:
            return RAGAnswer(answer=NO_ANSWER, sources=[])

        messages = build_messages(question, results)
        answer = self.llm.chat(messages)
        return RAGAnswer(answer=answer, sources=results)

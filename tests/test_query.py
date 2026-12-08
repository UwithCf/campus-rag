import unittest

from campus_rag.query import (
    MAX_EXPANSIONS,
    ExpandedSearchEngine,
    describe_mode,
    expand_query,
    expand_terms,
)


class ExpandQueryTest(unittest.TestCase):
    def test_colloquial_terms_are_expanded(self):
        expanded = expand_query("挂科了还能顺利毕业吗")
        self.assertTrue(expanded.startswith("挂科了还能顺利毕业吗"))
        for term in ("不及格", "补考", "重修"):
            self.assertIn(term, expanded)

    def test_original_question_is_kept(self):
        query = "想换专业要提前多久申请"
        expanded = expand_query(query)
        self.assertTrue(expanded.startswith(query))
        self.assertIn("转专业", expanded)

    def test_existing_alias_is_not_duplicated(self):
        terms = expand_terms("挂科和不及格有什么区别")
        self.assertNotIn("不及格", terms)
        self.assertIn("补考", terms)

    def test_unknown_question_is_unchanged(self):
        self.assertEqual(expand_query("食堂几点开门"), "食堂几点开门")

    def test_empty_question_is_unchanged(self):
        self.assertEqual(expand_query("   "), "")

    def test_expansion_limit(self):
        terms = expand_terms("挂科 换专业 学位证 申诉", limit=2)
        self.assertEqual(len(terms), 2)

    def test_zero_limit_disables_expansion(self):
        self.assertEqual(expand_terms("挂科", limit=0), [])

    def test_custom_synonyms(self):
        expanded = expand_query("选课", synonyms={"选课": ("退选",)})
        self.assertEqual(expanded, "选课 退选")

    def test_default_limit_is_small(self):
        terms = expand_terms("挂科 换专业 学位证 申诉 查成绩 借教室 四六级")
        self.assertLessEqual(len(terms), MAX_EXPANSIONS)


class FakeEngine:
    mode = "bm25"
    documents = ["文档"]
    chunks = ["片段"]

    def __init__(self):
        self.queries = []

    def search(self, query, top_k=3):
        self.queries.append((query, top_k))
        return ["结果"]


class FakeHybridEngine(FakeEngine):
    mode = "hybrid"


class ExpandedEngineTest(unittest.TestCase):
    def test_mode_is_composed_from_base_mode(self):
        self.assertEqual(
            ExpandedSearchEngine(FakeEngine()).mode, "bm25+expand"
        )
        self.assertEqual(
            ExpandedSearchEngine(FakeHybridEngine()).mode, "hybrid+expand"
        )

    def test_search_rewrites_query_and_passes_top_k(self):
        base = FakeEngine()
        engine = ExpandedSearchEngine(base)
        results = engine.search("挂科了还能毕业吗", top_k=2)
        self.assertEqual(results, ["结果"])
        query, top_k = base.queries[0]
        self.assertEqual(top_k, 2)
        self.assertIn("不及格", query)
        self.assertEqual(engine.expand("挂科"), "挂科 不及格 补考 重修")

    def test_exposes_documents_and_chunks(self):
        engine = ExpandedSearchEngine(FakeEngine())
        self.assertEqual(engine.documents, ["文档"])
        self.assertEqual(engine.chunks, ["片段"])


class DescribeModeTest(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(describe_mode("bm25"), ("BM25 检索", "得分"))
        self.assertEqual(
            describe_mode("bm25+expand"), ("BM25 检索 + 查询改写", "得分")
        )
        self.assertEqual(
            describe_mode("hybrid"), ("BM25 + LSA 混合检索", "融合得分")
        )
        self.assertEqual(
            describe_mode("hybrid+expand"),
            ("BM25 + LSA 混合检索 + 查询改写", "融合得分"),
        )


if __name__ == "__main__":
    unittest.main()

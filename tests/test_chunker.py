"""文本切分的边界测试。

切分是检索质量的源头：一条规定被拦腰截断，后面再好的检索也捞不回来。
所以这里覆盖的不只是"能跑"，而是每个边界到底产出什么样的片段。
"""

import dataclasses
import unittest

from campus_rag.chunker import (
    Chunk,
    _chunk_paragraph,
    _is_heading,
    _merge_headings,
    chunk_text,
    normalize,
    split_paragraphs,
    split_sentences,
)


class NormalizeTest(unittest.TestCase):
    def test_windows_and_old_mac_newlines_are_unified(self):
        self.assertEqual(normalize("第一行\r\n第二行\r第三行"), "第一行\n第二行\n第三行")

    def test_full_width_spaces_become_single_space(self):
        self.assertEqual(normalize("奖学金\u3000\u3000每年 8000 元"), "奖学金 每年 8000 元")

    def test_runs_of_blank_lines_collapse_to_one(self):
        self.assertEqual(normalize("甲\n\n\n\n\n乙"), "甲\n\n乙")

    def test_outer_whitespace_is_stripped(self):
        self.assertEqual(normalize("  \n  正文  \n  "), "正文")

    def test_whitespace_only_becomes_empty(self):
        self.assertEqual(normalize("   \n\t\n  "), "")


class SplitParagraphsTest(unittest.TestCase):
    def test_blank_line_separates_paragraphs(self):
        self.assertEqual(split_paragraphs("甲\n\n乙\n\n丙"), ["甲", "乙", "丙"])

    def test_whitespace_around_separator_is_tolerated(self):
        self.assertEqual(split_paragraphs("甲\n   \n乙"), ["甲", "乙"])

    def test_single_newline_does_not_split(self):
        self.assertEqual(split_paragraphs("甲\n乙"), ["甲\n乙"])

    def test_empty_input_gives_no_paragraphs(self):
        self.assertEqual(split_paragraphs("   \n\n  "), [])


class SplitSentencesTest(unittest.TestCase):
    def test_chinese_period_splits(self):
        self.assertEqual(split_sentences("第一句。第二句。"), ["第一句。", "第二句。"])

    def test_multiple_terminators_are_all_honoured(self):
        text = "问号？感叹！分号；英文问号?英文感叹!英文分号;"
        self.assertEqual(len(split_sentences(text)), 6)

    def test_newline_also_ends_a_sentence(self):
        self.assertEqual(split_sentences("甲\n乙"), ["甲", "乙"])

    def test_trailing_fragment_without_terminator_is_kept(self):
        self.assertEqual(split_sentences("说完。没说完"), ["说完。", "没说完"])

    def test_empty_input_gives_no_sentences(self):
        self.assertEqual(split_sentences(""), [])

    def test_whitespace_only_line_yields_no_empty_sentence(self):
        """空行（只有空格）不能产出空句子。

        段落文本里常夹着"缩进空格 + 换行"，如果这里不做 ``strip()`` 判断，
        就会往句子列表里塞 ``''``，后面按长度打包时会被当成一个合法句子，
        最终在片段之间产生空档。
        """
        self.assertEqual(split_sentences("甲\n \n乙"), ["甲", "乙"])
        self.assertTrue(all(sentence.strip() for sentence in split_sentences("甲\n \n乙")))


class HeadingTest(unittest.TestCase):
    def test_short_paragraph_without_period_is_heading(self):
        self.assertTrue(_is_heading("第三章 奖学金评定"))

    def test_long_paragraph_is_not_heading(self):
        self.assertFalse(_is_heading("这是一个很长的段落" * 5))

    def test_short_paragraph_ending_with_period_is_not_heading(self):
        self.assertFalse(_is_heading("共十条。"))

    def test_heading_at_max_length_is_still_heading(self):
        self.assertTrue(_is_heading("标题" * 15))  # 恰好 30 字


class MergeHeadingsTest(unittest.TestCase):
    def test_heading_is_glued_to_following_body(self):
        merged = _merge_headings(["第三章 奖学金", "每年评一次。"])
        self.assertEqual(merged, ["第三章 奖学金\n每年评一次。"])

    def test_consecutive_headings_are_stacked(self):
        merged = _merge_headings(["第一章 总则", "第一节 目的", "为规范管理。"])
        self.assertEqual(merged, ["第一章 总则\n第一节 目的\n为规范管理。"])

    def test_trailing_heading_without_body_is_kept(self):
        """文档以标题结尾时不能把它丢掉。"""
        merged = _merge_headings(["正文内容。", "附录"])
        self.assertEqual(merged, ["正文内容。", "附录"])

    def test_plain_paragraphs_pass_through(self):
        merged = _merge_headings(["甲。", "乙。"])
        self.assertEqual(merged, ["甲。", "乙。"])


class ChunkParagraphTest(unittest.TestCase):
    def test_short_paragraph_is_one_piece(self):
        self.assertEqual(_chunk_paragraph("一句话。", size=100, overlap=10), ["一句话。"])

    def test_sentences_pack_until_size_limit(self):
        pieces = _chunk_paragraph("甲乙丙。丁戊己。庚辛壬。", size=10, overlap=0)
        self.assertTrue(all(len(piece) <= 10 for piece in pieces))
        self.assertGreater(len(pieces), 1)

    def test_overlap_carries_tail_into_next_piece(self):
        pieces = _chunk_paragraph("第一句。第二句。第三句。", size=9, overlap=3)
        self.assertIn(pieces[0][-3:], pieces[1])

    def test_over_long_sentence_is_windowed(self):
        """没有标点的超长行必须硬切，不能被当成一个巨大片段放过。"""
        line = "字" * 250
        pieces = _chunk_paragraph(line, size=100, overlap=20)
        self.assertEqual(len(pieces), 3)
        self.assertTrue(all(len(piece) <= 100 for piece in pieces))
        self.assertEqual("".join(pieces)[:100], pieces[0])

    def test_over_long_sentence_after_buffer_flushes_first(self):
        """超长句前面已经攒了短句时，先冲掉攒的缓冲再硬切。"""
        pieces = _chunk_paragraph("短句。" + "字" * 120, size=50, overlap=10)
        self.assertEqual(pieces[0], "短句。")
        self.assertTrue(all(len(piece) <= 50 for piece in pieces[1:]))

    def test_empty_paragraph_gives_no_pieces(self):
        self.assertEqual(_chunk_paragraph("", size=100, overlap=10), [])

    def test_overlap_only_pieces_are_skipped(self):
        """窗口末尾只剩空白时不应产出空片段。"""
        pieces = _chunk_paragraph("字" * 101 + " ", size=100, overlap=0)
        self.assertTrue(all(piece.strip() for piece in pieces))

    def test_window_landing_entirely_on_spaces_is_dropped(self):
        """窗口正好落在一串空格上时，这一片必须整片丢掉。

        只看 ``piece.strip()`` 为假是不够的：如果实现改成
        ``pieces.append(piece.strip())`` 而不先判断，就会往结果里塞空串，
        下游会把它当成一个"命中了但没内容"的片段。
        """
        pieces = _chunk_paragraph("a" + " " * 20 + "b", size=10, overlap=0)
        self.assertEqual(pieces, ["a", "b"])
        self.assertTrue(all(piece.strip() for piece in pieces))

    def test_tail_plus_sentence_longer_than_window_is_truncated(self):
        """上一片的尾巴加上新句子超过窗口时，只保留窗口内的尾部。

        这是 ``overlap`` 与"句子不可拆"两条约束打架的地方：拼接结果超长，
        只能从尾部截断，保证任何片段都不超过 size。
        """
        pieces = _chunk_paragraph("甲" * 8 + "。" + "乙" * 8 + "。", size=10, overlap=5)
        self.assertEqual(pieces[0], "甲甲甲甲甲甲甲甲。")
        self.assertEqual(pieces[1], "。乙乙乙乙乙乙乙乙。")
        self.assertTrue(all(len(piece) <= 10 for piece in pieces))

    def test_paragraph_entry_also_validates_window(self):
        """``_chunk_paragraph`` 能被单独调用，所以它也必须自己设防。

        之前只有 ``chunk_text`` 校验参数，直接调用内部函数时 ``size=0``
        会让 ``range(0, n, 0)`` 抛 ``ValueError: range() arg 3 must not be zero``
        ——错误信息完全看不出是调用方传错了参数。
        """
        with self.assertRaises(ValueError) as context:
            _chunk_paragraph("甲。", size=0, overlap=0)
        self.assertIn("size 必须大于 0", str(context.exception))

        with self.assertRaises(ValueError) as context:
            _chunk_paragraph("甲。", size=5, overlap=5)
        self.assertIn("0 <= overlap < size", str(context.exception))


class ChunkTextTest(unittest.TestCase):
    def test_each_piece_respects_size(self):
        chunks = chunk_text("这是第一句话。" * 200, "a.txt", size=100, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.text) <= 100 for chunk in chunks))

    def test_indexes_are_continuous_from_zero(self):
        chunks = chunk_text("甲。乙。丙。丁。戊。", "a.txt", size=8, overlap=2)
        self.assertEqual([chunk.index for chunk in chunks], list(range(len(chunks))))

    def test_source_is_recorded_on_every_chunk(self):
        chunks = chunk_text("甲。乙。", "手册.md", size=10, overlap=0)
        self.assertTrue(all(chunk.source == "手册.md" for chunk in chunks))

    def test_chunk_is_frozen_dataclass(self):
        chunk = Chunk(text="甲", source="a.txt", index=0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            chunk.text = "乙"  # type: ignore[misc]

    def test_heading_does_not_become_its_own_chunk(self):
        """只有标题的碎片最没用——它必须并进正文。"""
        text = "第三章 奖学金评定\n\n每年十月评审一次。"
        chunks = chunk_text(text, "a.txt", size=300, overlap=0)
        self.assertEqual(len(chunks), 1)
        self.assertIn("第三章", chunks[0].text)
        self.assertIn("每年十月", chunks[0].text)

    def test_empty_text_gives_no_chunks(self):
        self.assertEqual(chunk_text("   \n\n  ", "a.txt"), [])

    def test_zero_size_is_rejected(self):
        with self.assertRaises(ValueError) as context:
            chunk_text("甲。", "a.txt", size=0)
        self.assertIn("size 必须大于 0", str(context.exception))

    def test_negative_size_is_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("甲。", "a.txt", size=-1)

    def test_overlap_equal_to_size_is_rejected(self):
        """overlap == size 会让窗口原地踏步，必须拒绝。"""
        with self.assertRaises(ValueError) as context:
            chunk_text("甲。", "a.txt", size=10, overlap=10)
        self.assertIn("0 <= overlap < size", str(context.exception))

    def test_negative_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("甲。", "a.txt", size=10, overlap=-1)

    def test_single_short_text_is_one_chunk(self):
        chunks = chunk_text("只有一句话。", "a.txt")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "只有一句话。")


if __name__ == "__main__":
    unittest.main()

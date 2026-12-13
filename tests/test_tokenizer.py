"""Unit tests for Vietnamese tokenization and Unicode NFD fingerspelling decomposition."""

from vsl.retrieval.tokenizer import (
    decompose_vietnamese_word,
    is_punctuation,
    split_words_and_punctuation,
)


def test_split_words_and_punctuation():
    tokens = split_words_and_punctuation("Chào bạn, tôi muốn đi siêu thị!")
    assert tokens == ["Chào", "bạn", ",", "tôi", "muốn", "đi", "siêu", "thị", "!"]


def test_is_punctuation():
    assert is_punctuation(",")
    assert is_punctuation("?")
    assert not is_punctuation("bạn")


def test_decompose_vietnamese_preserves_vowel_diacritics_and_extracts_tone():
    chars, tone = decompose_vietnamese_word("tiếng")
    assert chars == ["t", "i", "ê", "n", "g"]
    assert tone == "dấu sắc"

    chars2, tone2 = decompose_vietnamese_word("đường")
    assert chars2 == ["đ", "ư", "ơ", "n", "g"]
    assert tone2 == "dấu huyền"

    chars3, tone3 = decompose_vietnamese_word("hỏi")
    assert chars3 == ["h", "o", "i"]
    assert tone3 == "dấu chấm hỏi"

    chars4, tone4 = decompose_vietnamese_word("mã")
    assert chars4 == ["m", "a"]
    assert tone4 == "dấu ngã"

    chars5, tone5 = decompose_vietnamese_word("bạn")
    assert chars5 == ["b", "a", "n"]
    assert tone5 == "dấu nặng"

    chars6, tone6 = decompose_vietnamese_word("cơm")
    assert chars6 == ["c", "ơ", "m"]
    assert tone6 is None

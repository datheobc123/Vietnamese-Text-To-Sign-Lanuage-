"""Unit tests for VSL dictionary loading and greedy/fingerspelling retrieval."""

from vsl.config import MAPPING_FILE
from vsl.retrieval.dictionary import SignDictionary
from vsl.retrieval.retriever import SignRetriever


def test_dictionary_loads_and_prefers_southern_dialect():
    dictionary = SignDictionary(MAPPING_FILE)
    assert len(dictionary) > 3000
    assert dictionary.lookup("chào") == "W00489"
    assert dictionary.lookup("bạn") == "W00110N"
    assert dictionary.lookup("địa chỉ") == "D0001N"


def test_greedy_longest_ngram_match():
    retriever = SignRetriever(mapping_file=MAPPING_FILE, load_semantic=False)
    records = retriever.retrieve_with_trace("Địa chỉ, chào bạn!", search_mode="greedy")
    spans = [r.source_span for r in records]
    types = [r.match_type for r in records]
    ids = [r.video_id for r in records]

    assert spans == ["địa chỉ", "chào", "bạn"]
    assert types == ["exact", "exact", "exact"]
    assert ids == ["D0001N", "W00489", "W00110N"]


def test_oov_fingerspelling_fallback():
    retriever = SignRetriever(mapping_file=MAPPING_FILE, load_semantic=False)
    records = retriever.retrieve_with_trace("cáb", search_mode="greedy")
    assert [r.matched_token for r in records] == ["c", "a", "b", "dấu sắc"]
    assert [r.match_type for r in records] == [
        "fingerspell_char",
        "fingerspell_char",
        "fingerspell_char",
        "fingerspell_tone",
    ]

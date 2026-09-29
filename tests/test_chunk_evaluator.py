import pytest
from qp_pipeline.ChunkEvaluator import ChunkEvaluator

PROSE = (
    "Mitosis is the process by which a eukaryotic cell divides into two genetically "
    "identical daughter cells. It proceeds through prophase, metaphase, anaphase and "
    "telophase, followed by cytokinesis, which splits the cytoplasm."
)


@pytest.fixture
def ev():
    return ChunkEvaluator()


def test_good_prose_accepted(ev):
    r = ev.evaluate_chunk(PROSE, {"section_header": "Cell division"})
    assert r["should_use"] is True
    assert r["content_type"] == "main_content"
    assert 50 <= r["quality_score"] <= 100


def test_quality_score_rewards_length_and_sentence_shape(ev):
    short = ev.evaluate_chunk("Cells divide by mitosis and then they grow again", {})
    good = ev.evaluate_chunk(PROSE * 3, {"section_header": "Cell division"})
    assert good["quality_score"] > short["quality_score"]


@pytest.mark.parametrize("text", ["", "   ", "too short"])
def test_empty_or_tiny_rejected(ev, text):
    r = ev.evaluate_chunk(text, {})
    assert (r["should_use"], r["reason"]) == (False, "Too short/Empty")


@pytest.mark.parametrize(
    "header", ["Table of Contents", "References", "Bibliography", "Acknowledgements", "Index"]
)
def test_excluded_headers_rejected(ev, header):
    r = ev.evaluate_chunk(PROSE, {"section_header": header})
    assert r["should_use"] is False
    assert r["content_type"] == "metadata"


def test_header_fallback_keys_are_checked(ev):
    assert ev.evaluate_chunk(PROSE, {"Header 2": "References"})["should_use"] is False


def test_forbidden_prefix_rejected(ev):
    r = ev.evaluate_chunk("Figure: " + PROSE, {})
    assert (r["should_use"], r["reason"]) == (False, "Forbidden prefix")


def test_copyright_rejected(ev):
    r = ev.evaluate_chunk("Copyright 2024. All rights reserved. " + PROSE, {})
    assert (r["should_use"], r["reason"]) == (False, "Metadata keyword detected")


def test_short_link_chunk_rejected(ev):
    r = ev.evaluate_chunk("See https://example.com/some/long/path/for/more/details here", {})
    assert (r["should_use"], r["reason"]) == (False, "Citation/Link chunk")


def test_long_text_with_url_is_fine(ev):
    assert ev.evaluate_chunk(PROSE + " More at https://example.com.", {})["should_use"] is True


def test_toc_by_dot_leaders_rejected(ev):
    toc = "\n".join(f"Chapter {i} ........ {i * 10}" for i in range(1, 8))
    r = ev.evaluate_chunk(toc, {})
    assert (r["should_use"], r["content_type"]) == (False, "toc")


def test_toc_keyword_rejected(ev):
    r = ev.evaluate_chunk("Table of Contents\n" + PROSE, {})
    assert r["content_type"] == "toc"


def test_code_block_accepted_with_fixed_score(ev):
    code = "def add(a, b):\n    return a + b\n\nprint(add(1, 2))\nresult = add(3, 4)\n"
    r = ev.evaluate_chunk(code, {})
    assert (r["should_use"], r["content_type"], r["quality_score"]) == (True, "code", 85)


def test_low_alpha_rejected(ev):
    r = ev.evaluate_chunk("1234 5678 9012 3456 7890 1234 5678 9012 3456 7890 -- ++ 11", {})
    assert r["should_use"] is False
    assert r["reason"].startswith("Low alpha")


def test_useful_table_accepted(ev):
    rows = "\n".join(f"| {i} | {i * 2} | {i * 3} |" for i in range(10))
    r = ev.evaluate_chunk(rows, {"section_header": "Results"})
    assert (r["should_use"], r["content_type"], r["quality_score"]) == (True, "table", 75)


def test_evaluate_chunks_statistics(ev):
    chunks = [
        {"content": PROSE, "metadata": {}},
        {"content": "x", "metadata": {}},
        {"content": PROSE, "metadata": {"section_header": "References"}},
    ]
    stats = ev.evaluate_chunks(chunks)
    assert (stats["total_chunks"], stats["accepted_chunks"], stats["rejected_chunks"]) == (3, 1, 2)
    assert stats["acceptance_rate"] == pytest.approx(100 / 3)
    assert stats["rejection_reasons"]["Too short/Empty"] == 1
    assert all("evaluation" in c for c in stats["evaluated_chunks"])
    assert "evaluation" not in chunks[0]  # input list is not mutated


def test_filter_chunks_returns_only_usable(ev):
    kept = ev.filter_chunks(
        [{"content": PROSE, "metadata": {}}, {"content": "", "metadata": {}}]
    )
    assert len(kept) == 1 and kept[0]["evaluation"]["should_use"]


def test_evaluate_empty_list(ev):
    stats = ev.evaluate_chunks([])
    assert stats["acceptance_rate"] == 0 and stats["average_quality_score"] == 0

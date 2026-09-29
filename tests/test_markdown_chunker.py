"""Golden-file tests. Regenerate after an intentional change with QP_UPDATE_GOLDEN=1."""

import json
import os
from pathlib import Path

import pytest
import qp_pipeline.MarkdownChunker as mc

GOLDEN = Path(__file__).parent / "golden"
SAMPLES = sorted(p.stem for p in GOLDEN.glob("*.md"))
KEEP = ("content", "metadata", "estimated_tokens", "chunk_index")


@pytest.fixture(autouse=True)
def deterministic_tokens(monkeypatch):
    # count_tokens uses tiktoken when it can fetch its vocab, else len/4. Pin the
    # fallback so boundaries don't depend on network access or the tiktoken version.
    monkeypatch.setattr(mc, "count_tokens", lambda t: max(1, len(t) // 4) if t else 0)


def _chunk(text: str):
    return mc.MarkdownChunker(mc.ChunkConfig(max_chunk_tokens=60, min_chunk_tokens=10)).process(text)


@pytest.mark.parametrize("name", SAMPLES)
def test_matches_golden(name):
    chunks = _chunk((GOLDEN / f"{name}.md").read_text())
    actual = [{k: c[k] for k in KEEP} for c in chunks]
    golden_file = GOLDEN / f"{name}.chunks.json"
    if os.environ.get("QP_UPDATE_GOLDEN"):
        golden_file.write_text(json.dumps(actual, indent=2, ensure_ascii=False) + "\n")
    assert actual == json.loads(golden_file.read_text())


@pytest.mark.parametrize("name", SAMPLES)
def test_chunk_links_and_ids(name):
    chunks = _chunk((GOLDEN / f"{name}.md").read_text())
    ids = [c["chunk_id"] for c in chunks]
    assert len(set(ids)) == len(ids)
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert chunks[0]["prev_chunk_id"] is None and chunks[-1]["next_chunk_id"] is None
    for a, b in zip(chunks, chunks[1:]):
        assert a["next_chunk_id"] == b["chunk_id"] and b["prev_chunk_id"] == a["chunk_id"]


def test_code_table_and_math_are_never_split_or_mixed():
    types = {}
    for name in ("code_and_table", "math_and_headers"):
        for c in _chunk((GOLDEN / f"{name}.md").read_text()):
            types.setdefault(c["metadata"]["content_type"], []).append(c["content"])
    assert types["code"][0].startswith("```") and types["code"][0].rstrip().endswith("```")
    assert types["table"][0].lstrip().startswith("|")
    assert types["math"][0].startswith("$$") and types["math"][0].endswith("$$")


def test_empty_input_gives_no_chunks():
    assert _chunk("") == []


def test_no_content_is_lost():
    text = (GOLDEN / "prose_sections.md").read_text()
    joined = " ".join(c["content"] for c in _chunk(text))
    for phrase in ("RuBisCO", "cytokinesis", "splits water molecules"):
        assert phrase in joined

"""The prompt sets in qp_pipeline/prompts.py. `baseline` must stay byte-identical to the original
Enricher prompts; the experiment sets must keep the properties they were designed for."""

import json
from pathlib import Path

import pytest
from llm_stub import StubLLM
from qp_pipeline.Enricher import LLMClient
from qp_pipeline.prompts import DEFAULT_PROMPT_SET, PROMPT_SETS, get_prompt_set

GOLDEN = Path(__file__).parent / "golden" / "enricher_baseline_prompts.json"
CHUNK = "Mitosis is cell division. " * 6


def _record(prompts):
    """Drive the real LLMClient against the stub and return every (role, content) list it sent."""
    with StubLLM() as stub:
        c = LLMClient(stub.url, timeout=5, max_retries=0, prompts=prompts)
        c.generate_metadata(CHUNK, "History:\n- earlier", estimated_tokens=100)
        c.generate_question_candidates(
            {"content": CHUNK, "estimated_tokens": 60, "content_type": "prose"}, "History:\n- earlier"
        )
        c.generate_question_candidates(
            {"content": "$$E=mc^2$$", "estimated_tokens": 250, "content_type": "math"}, "NEXT: x"
        )
        c.generate_reference_answer("What is mitosis?", CHUNK, "Mitosis is cell division. Mitosis is cell division.")
        c.generate_reference_answer("What is mitosis?", CHUNK)
        return [[(m["role"], m["content"]) for m in r["messages"]] for r in stub.requests]


def test_baseline_prompts_are_unchanged():
    expected = [[tuple(m) for m in req] for req in json.loads(GOLDEN.read_text())]
    assert _record(get_prompt_set("baseline")) == expected


def test_registry_and_default():
    assert {"baseline", "nohint", "grounded", "fewshot", "bloom_fewshot", "combined", "combined_fewshot"} <= set(
        PROMPT_SETS
    )
    assert all(ps.name == name for name, ps in PROMPT_SETS.items())
    assert DEFAULT_PROMPT_SET in PROMPT_SETS


def test_default_is_fewshot(monkeypatch):
    monkeypatch.delenv("QP_PROMPT_SET", raising=False)
    assert DEFAULT_PROMPT_SET == "fewshot"
    assert get_prompt_set().name == "fewshot"


def test_env_var_selects_the_set(monkeypatch):
    monkeypatch.setenv("QP_PROMPT_SET", "GROUNDED")
    assert get_prompt_set().name == "grounded"
    assert get_prompt_set("nohint").name == "nohint"  # an explicit name wins
    monkeypatch.setenv("QP_PROMPT_SET", "nope")
    with pytest.raises(ValueError, match="unknown prompt set"):
        get_prompt_set()


def test_nohint_only_removes_the_reasoning_hint():
    base, nohint = get_prompt_set("baseline"), get_prompt_set("nohint")
    for a, b in (
        (base.metadata("t", "c"), nohint.metadata("t", "c")),
        (base.questions("t", "c", "Easy", "i", 2), nohint.questions("t", "c", "Easy", "i", 2)),
    ):
        assert "5 words" in a.system and "5 words" not in b.system
        assert a.user == b.user
    assert base.answer("q", "t", "x" * 30) == nohint.answer("q", "t", "x" * 30)


@pytest.mark.parametrize("name", ["grounded", "fewshot", "bloom_fewshot", "combined", "combined_fewshot"])
def test_strict_sets_forbid_meta_references_and_extras(name):
    ps = get_prompt_set(name)
    q = ps.combined_qa("t", "c", 2, "prose").user if ps.combined else ps.questions("t", "c", "Easy", "i", 2).user
    assert '"the passage"' in q and "Self-contained" in q
    a = ps.combined_qa("t", "c", 2, "prose").user if ps.combined else ps.answer("q", "t", "x" * 30).user
    assert "at most " in a and "NOT_ENOUGH_INFORMATION" in a and "o hedging" in a


def test_difficulty_levels_are_cognitive_not_topical():
    levels = get_prompt_set("grounded").difficulty_instructions("prose")
    assert set(levels) == {"Easy", "Medium", "Hard"}
    assert "RECALL" in levels["Easy"] and "CONNECT" in levels["Hard"]
    assert "limitations" not in levels["Hard"]  # the old wording invited outside knowledge
    assert get_prompt_set("grounded").difficulty_instructions("math") == get_prompt_set(
        "baseline"
    ).difficulty_instructions("math")


def test_fewshot_examples_use_another_domain():
    ps = get_prompt_set("fewshot")
    q = ps.questions("TARGET", "ctx", "Easy", "lvl", 1).user
    assert "photosynthesis" in q.lower() and "different topic" in q
    assert "different topic" in ps.answer("q", "t", "x" * 30).user


def test_combined_sets_make_one_call_and_carry_answers():
    with StubLLM() as stub:
        c = LLMClient(stub.url, timeout=5, max_retries=0, prompts=get_prompt_set("combined"))
        c.generate_question_candidates({"content": CHUNK, "estimated_tokens": 60, "content_type": "prose"}, "ctx")
    assert len(stub.chat_requests()) == 1  # not one call per difficulty


def test_combined_output_is_filtered_by_level_and_count():
    questions = [
        "What is mitosis?",
        "How do chromosomes align before anaphase?",
        "Why does cytokinesis follow telophase?",
        "Which phase separates sister chromatids?",
        "What is the role of spindle fibres?",
        "When does the nuclear envelope reform?",
    ]
    quotes = [
        "alpha beta gamma delta epsilon zeta",
        "one two three four five six seven",
        "red orange yellow green blue indigo",
        "north south east west up down forward",
        "spring summer autumn winter rainy dry",
        "iron copper silver gold zinc lead",
    ]

    class Fake(LLMClient):
        def _call_model(self, sys_prompt, user_prompt, answer_tokens=0):
            qa = [
                {"question": questions[i], "source_quote": quotes[i], "answer": "A.", "difficulty": d}
                for i, d in enumerate(["easy", "Medium", "Hard", "Hard", "Impossible", "Easy"])
            ]
            return {"qa_pairs": qa + ["junk"]}

    c = Fake("http://localhost:1/v1", prompts=get_prompt_set("combined"))
    out = c.generate_question_candidates({"content": CHUNK, "estimated_tokens": 60, "content_type": "prose"}, "ctx")
    per_diff = 1  # 60 tokens -> 1 per level
    assert sorted(o["difficulty"] for o in out) == ["Easy", "Hard", "Medium"] and len(out) == 3 * per_diff
    assert all(o["answer"] == "A." for o in out)


def test_bloom_fewshot_keeps_the_stored_tiers_but_names_bloom_levels():
    ps = get_prompt_set("bloom_fewshot")
    levels = ps.difficulty_instructions("prose")
    assert list(levels) == ["Easy", "Medium", "Hard"]  # the DB only allows these three
    assert "REMEMBER" in levels["Easy"] and "UNDERSTAND" in levels["Medium"] and "APPLY" in levels["Hard"]
    assert "everything needed must still be in the chunk" in levels["Hard"]
    assert ps.difficulty_instructions("math") == get_prompt_set("baseline").difficulty_instructions("math")


def test_bloom_fewshot_shows_all_three_tiers_and_allows_longer_hard_answers():
    ps = get_prompt_set("bloom_fewshot")
    q = ps.questions("TARGET", "ctx", "Hard", "lvl", 1).user
    assert all(f'"difficulty": "{d}"' in q for d in ("Easy", "Medium", "Hard"))
    assert "different topic" in q and "three consecutive" in q
    a = ps.answer("q", "t", "x" * 30).user
    assert "at most 70 words" in a and "different topic" in a
    assert "at most 45 words" in get_prompt_set("fewshot").answer("q", "t", "x" * 30).user  # fewshot unchanged

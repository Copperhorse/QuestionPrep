"""
The labelled scoring cases from evals/scoring_cases.py, run through the REAL LogicEngine with the
real bge + NLI models. Slow (model load) and needs the weights cached or downloadable, so it is
skipped by default:

    uv run pytest -m gpu            # QP_DEVICE=cpu also works, just slower

This is what the old test_game_loop.py meant to do but couldn't: it scored a copy of the engine.
"""

import pytest
from qp_pipeline.game_loop import LogicEngine, QuestionObj
from scoring_cases import REFERENCES, TEST_CASES

pytestmark = pytest.mark.gpu

# Kinds where the engine currently scores outside the intended band (measured 2026-09-29 on
# the real models). strict xfail: when scoring is fixed these start passing, fail as XPASS,
# and the entry should be deleted.
KNOWN_MISSES = {
    "cutoff": (
        "answers cut off mid-sentence still score 0.8-1.0: the only penalty is proportional to the "
        "missing length, and the lexical/bi-encoder/NLI stages don't notice a missing tail"
    ),
    "terminology": "correct answers in different jargon are scored ~0.28 (NLI says neutral, bi-encoder is 0.81)",
}


@pytest.fixture(scope="module")
def engine():
    if LogicEngine._get_bi_encoder() is None:
        pytest.skip("bi-encoder unavailable")
    LogicEngine._get_ce_model()
    return LogicEngine.__new__(LogicEngine)


def _score(engine, case):
    q = QuestionObj("q", f"Explain {case['domain']}.", REFERENCES[case["domain"]], "open", "Medium", [])
    return engine.analyze_response(q, case["user_answer"])


def _params():
    for case in TEST_CASES:
        marks = []
        if case["kind"] in KNOWN_MISSES:
            marks.append(pytest.mark.xfail(strict=True, reason=KNOWN_MISSES[case["kind"]]))
        yield pytest.param(case, id=case["name"], marks=marks)


@pytest.mark.parametrize("case", _params())
def test_similarity_is_inside_the_expected_band(engine, case):
    lo, hi = case["band"]
    r = _score(engine, case)
    assert lo <= r.similarity <= hi, f"{case['kind']}: {r.similarity:.3f} not in [{lo}, {hi}] ({r.grader})"


def test_verbatim_copy_takes_the_lexical_path(engine):
    case = next(c for c in TEST_CASES if c["kind"] == "verbatim")
    r = _score(engine, case)
    assert r.grader.startswith("lexical") and r.similarity >= 0.99


@pytest.mark.parametrize("domain", list(REFERENCES))
def test_contradiction_scores_below_paraphrase_and_unrelated_below_both(engine, domain):
    by_kind = {c["kind"]: _score(engine, c).similarity for c in TEST_CASES if c["domain"] == domain}
    assert by_kind["contradiction"] < by_kind["paraphrase"]
    assert by_kind["unrelated"] < by_kind["paraphrase"]
    assert by_kind["contradiction"] < by_kind["detailed"]


def test_contradictions_are_detected_by_the_nli_stage(engine):
    for case in (c for c in TEST_CASES if c["kind"] == "contradiction"):
        assert _score(engine, case).nli.is_contradictory, case["name"]

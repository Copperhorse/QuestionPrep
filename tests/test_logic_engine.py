"""
LogicEngine scoring against fake encoders: the vectors and logits are chosen so every
threshold and branch in analyze_response has an exact, hand-computed expectation.
Real-model behaviour is covered separately by test_scoring_real_models.py (-m gpu).
"""

import numpy as np
import pytest
from conftest import FakeBiEncoder, FakeCrossEncoder, seed_file
from qp_pipeline import game_loop as gl
from qp_pipeline.game_loop import (
    InterviewSession,
    InterviewState,
    LogicEngine,
    NLIResult,
    QuestionObj,
)

REF = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"  # 12 words, 64 chars
ANS = "quick brown foxes jump over lazy dogs while singing loud songs today!"  # same length class
assert 0.85 <= len(ANS) / len(REF) <= 1.5

# Unit vectors whose cosine with REF's vector (1,0,0) is exactly the number in the name.
V_REF = [1.0, 0.0, 0.0]
V_1_0 = [1.0, 0.0, 0.0]
V_0_6 = [0.6, 0.8, 0.0]
V_0_2 = [0.2, float(np.sqrt(1 - 0.04)), 0.0]

E4 = (0.0, 4.0, 0.0)  # entailment  p ≈ 0.965
C4 = (4.0, 0.0, 0.0)  # contradiction p ≈ 0.965
N3 = (0.0, 0.0, 3.0)  # neutral     p ≈ 0.909, p_entail ≈ 0.045
P_E4 = np.exp(4) / (np.exp(4) + 2)
P_N3 = np.exp(3) / (np.exp(3) + 2)
P_E_N3 = 1 / (np.exp(3) + 2)


@pytest.fixture
def engine():
    return LogicEngine.__new__(LogicEngine)  # scoring needs no DB


@pytest.fixture
def q():
    return QuestionObj("q1", "Explain it.", REF, "Fact", "Medium", [])


def score(engine, q, answer, bi_vec, logits, fake_models):
    bi, ce = fake_models
    bi.vectors = {REF: V_REF, answer: bi_vec}
    ce.logits = logits
    return engine.analyze_response(q, answer)


# ---------------------------------------------------------------- stage behaviour


def test_entailment_rewards_bi_score(engine, q, fake_models):
    r = score(engine, q, ANS, V_0_6, E4, fake_models)
    assert r.bi_score == pytest.approx(0.6, abs=1e-4)
    assert r.grader == "bi+ce"
    assert r.nli.verdict == "entailment"
    assert r.similarity == pytest.approx(0.6 * (1 + 0.15 * (P_E4 - 0.5)), abs=1e-3)
    assert r.similarity == r.confidence


def test_contradiction_caps_the_score(engine, q, fake_models):
    r = score(engine, q, ANS, V_0_6, C4, fake_models)
    assert r.nli.verdict == "contradiction" and r.nli.is_contradictory
    assert r.similarity == pytest.approx(0.6 * (1 - P_E4), abs=1e-3)  # p_contra == P_E4 by symmetry
    assert "contradicts" in r.feedback


def test_neutral_scales_by_entailment_confidence(engine, q, fake_models):
    r = score(engine, q, ANS, V_0_6, N3, fake_models)
    assert r.nli.verdict == "neutral"
    assert r.grader == "bi+ce"
    scale = gl.NEUTRAL_FLOOR + (1 - gl.NEUTRAL_FLOOR) * P_E_N3
    assert r.similarity == pytest.approx(0.6 * scale, abs=1e-3)


def test_neutral_override_when_bi_is_very_high(engine, q, fake_models):
    r = score(engine, q, ANS, V_1_0, N3, fake_models)
    assert r.grader == "bi-encoder (CE neutral override)"
    assert r.similarity == pytest.approx(1.0, abs=1e-4)


def test_low_confidence_ce_is_ignored(engine, q, fake_models):
    r = score(engine, q, ANS, V_0_6, (0.0, 0.3, 0.0), fake_models)  # max prob ≈ 0.40 < 0.60
    assert r.grader == "bi-encoder (CE ignored < 0.60)"
    assert r.similarity == pytest.approx(r.bi_score)


def test_ce_not_run_below_min_bi_score(engine, q, fake_models):
    _, ce = fake_models
    r = score(engine, q, ANS, V_0_2, E4, fake_models)
    assert r.bi_score < gl.CE_MIN_BI_SCORE
    assert ce.calls == [] and r.nli is None
    assert r.grader == "bi-encoder"
    assert "does not align" in r.feedback


def test_missing_cross_encoder_degrades_to_bi_only(engine, q, fake_models, monkeypatch):
    monkeypatch.setattr(LogicEngine, "_get_ce_model", classmethod(lambda cls: None))
    r = score(engine, q, ANS, V_0_6, E4, fake_models)
    assert r.nli is None and r.grader == "bi-encoder"
    assert r.similarity == pytest.approx(r.bi_score)


def test_missing_bi_encoder_scores_zero(engine, q, fake_models, monkeypatch):
    monkeypatch.setattr(LogicEngine, "_get_bi_encoder", classmethod(lambda cls: None))
    r = engine.analyze_response(q, ANS)
    assert r.bi_score == 0.0 and r.similarity == 0.0


def test_bi_score_is_clamped_to_unit_interval(engine, q, fake_models):
    r = score(engine, q, ANS, [-1.0, 0.0, 0.0], E4, fake_models)  # cosine = -1
    assert r.bi_score == 0.0


# ------------------------------------------------------------------ length guard


LONG_REF = " ".join(f"word{i}" for i in range(50))  # 50 words: long enough for the ratio checks
assert len(LONG_REF.split()) >= gl.LENGTH_CHECK_MIN_REF_WORDS


def long_q():
    return QuestionObj("q-long", "Explain it.", LONG_REF, "Fact", "Medium", [])


def score_long(engine, answer, fake_models, bi_vec=V_0_6):
    bi, ce = fake_models
    bi.vectors = {LONG_REF: V_REF, answer: bi_vec}
    ce.logits = (0.0, 0.3, 0.0)  # CE ignored -> similarity == bi (before any penalty)
    return engine.analyze_response(long_q(), answer)


def test_long_reference_penalises_a_short_answer_proportionally(engine, fake_models):
    short = " ".join(f"word{i}" for i in range(20)) + "."  # 40% of the reference
    r = score_long(engine, short, fake_models)
    ratio = len(short) / len(LONG_REF)
    assert ratio < gl.LENGTH_RATIO_MIN
    assert r.similarity == pytest.approx(r.bi_score * ratio / gl.LENGTH_RATIO_MIN, abs=1e-4)
    assert r.grader.endswith("(len penalty)") and "cut off" in r.feedback


def test_long_reference_flags_a_rambling_answer_without_penalty(engine, fake_models):
    rambling = " ".join(f"word{i}" for i in range(50)) + " " + " ".join(f"extra{i}" for i in range(40)) + "."
    assert len(rambling) / len(LONG_REF) > gl.LENGTH_RATIO_MAX
    r = score_long(engine, rambling, fake_models)
    assert r.similarity == pytest.approx(r.bi_score)
    assert "longer than the reference" in r.feedback


def test_short_reference_does_not_punish_a_short_complete_answer(engine, q, fake_models):
    """Generated references are 10-20 words; a correct 3-word answer is neither cut off nor penalised."""
    answer = "quick brown foxes."
    assert len(answer) / len(REF) < gl.LENGTH_RATIO_MIN
    r = score(engine, q, answer, V_0_6, (0.0, 0.3, 0.0), fake_models)
    assert r.similarity == pytest.approx(r.bi_score) and "len penalty" not in r.grader
    assert "cut off" not in r.feedback


def test_short_reference_does_not_call_a_normal_longer_answer_rambling(engine, q, fake_models):
    answer = " ".join(["quick brown foxes jump over lazy dogs while singing"] * 5) + "."  # 45 words, ratio > 3
    assert len(answer) / len(REF) > gl.LENGTH_RATIO_MAX and len(answer.split()) < gl.RAMBLING_MIN_WORDS
    r = score(engine, q, answer, V_0_6, (0.0, 0.3, 0.0), fake_models)
    assert r.similarity == pytest.approx(r.bi_score)
    assert "longer than the reference" not in r.feedback
    very_long = " ".join(["quick brown foxes jump over lazy dogs while singing"] * 12) + "."
    assert len(very_long.split()) >= gl.RAMBLING_MIN_WORDS
    assert "longer than the reference" in score(engine, q, very_long, V_0_6, (0.0, 0.3, 0.0), fake_models).feedback


def test_answer_that_stops_mid_sentence_is_penalised(engine, q, fake_models):
    cut = "quick brown foxes jump over lazy dogs while the"
    r = score(engine, q, cut, V_0_6, (0.0, 0.3, 0.0), fake_models)
    assert r.similarity == pytest.approx(r.bi_score * gl.CUTOFF_PENALTY, abs=1e-4)
    assert r.grader.endswith("(len penalty)") and "cut off" in r.feedback


@pytest.mark.parametrize(
    "text, reference, expected",
    [
        ("The client sends an", "", True),  # ends on a function word
        ("The follower becomes a candidate before it", "", True),  # pronoun after a subordinator
        ("then scaled and passed through a soft", "a softmax function", True),  # truncated word of the reference
        ("The encoder has N = 6 identical layers.", "", False),  # closing punctuation
        ("Six.", "The encoder has N = 6 identical layers.", False),  # short but complete
        ("They are concatenated and projected once more", "", False),  # no full stop, ends on a content word
        ("Queries and keys have dimension d_k", "", False),
        ("", "anything", False),
    ],
)
def test_cut_off_detection(text, reference, expected):
    assert gl._looks_cut_off(text, reference) is expected


# ------------------------------------------------------------- lexical override


def test_verbatim_copy_uses_lexical_override(engine, q, fake_models):
    bi, ce = fake_models
    bi.vectors = {}  # hashed bag-of-words: identical text -> cosine 1
    ce.logits = E4
    r = engine.analyze_response(q, REF)
    assert r.lexical_score == pytest.approx(1.0)
    assert r.grader == "lexical+bi+ce"
    assert r.similarity == pytest.approx(1.0, abs=1e-4)


def test_ce_contradiction_blocks_the_lexical_override(engine, q, fake_models):
    bi, ce = fake_models
    bi.vectors = {}
    ce.logits = C4
    r = engine.analyze_response(q, REF)
    assert r.grader == "bi+ce"  # no "lexical" prefix
    assert r.similarity < 0.1


def test_short_reference_cannot_be_a_verbatim_hit(engine, fake_models):
    """References under QUOTE_MIN_CHARS are never treated as grounded quotes."""
    short_ref = "Mitosis splits one cell into two."
    assert len(short_ref) < gl.QUOTE_MIN_CHARS
    bi, ce = fake_models
    bi.vectors = {}
    ce.logits = (0.0, 0.3, 0.0)
    r = engine.analyze_response(QuestionObj("q", "?", short_ref, "Fact", "Medium", []), short_ref)
    assert "lexical" not in r.grader


# --------------------------------------------------------------- helper functions


@pytest.mark.parametrize(
    "p_c, p_e, p_n, bi, expected, reason",
    [
        (0.80, 0.10, 0.10, 0.80, 0.80 * 0.20, "contradicts"),
        (0.10, 0.80, 0.10, 0.70, 0.70 * (1 + 0.15 * 0.30), "entails"),
        (0.10, 0.80, 0.10, 1.00, 1.00, "entails"),  # clamped at 1
        (0.40, 0.25, 0.35, 0.67, 0.67 * (gl.NEUTRAL_FLOOR + (1 - gl.NEUTRAL_FLOOR) * 0.25), "neutral"),
        (
            0.54,
            0.30,
            0.16,
            0.50,
            0.50 * (gl.NEUTRAL_FLOOR + (1 - gl.NEUTRAL_FLOOR) * 0.30),
            "neutral",
        ),  # just under 0.55
    ],
)
def test_apply_nli_adjustment(p_c, p_e, p_n, bi, expected, reason):
    got, why = LogicEngine._apply_nli_adjustment(bi, NLIResult(p_e, p_n, p_c))
    assert got == pytest.approx(expected) and why == reason


def test_nli_result_thresholds_and_verdict():
    assert NLIResult(0.5, 0.3, 0.2).is_entailed and NLIResult(0.5, 0.3, 0.2).verdict == "entailment"
    assert not NLIResult(0.49, 0.3, 0.21).is_entailed
    assert NLIResult(0.1, 0.35, 0.55).is_contradictory
    assert not NLIResult(0.1, 0.36, 0.54).is_contradictory


def test_nli_uses_both_directions_in_one_batched_call(engine, fake_models):
    _, ce = fake_models
    engine._nli_score(ANS, REF)
    assert ce.calls == [[(REF, ANS), (ANS, REF)]]  # [FWD: ref->user, REV: user->ref]


def test_reverse_contradiction_is_ignored(engine, fake_models):
    _, ce = fake_models
    ce.logits = lambda premise, hyp: N3 if premise == REF else C4  # FWD neutral, REV contradiction
    r = engine._nli_score(ANS, REF)
    assert r.verdict == "neutral" and r.p_contradiction < 0.1


def test_entailment_is_rewarded_from_either_direction(engine, fake_models):
    _, ce = fake_models
    ce.logits = lambda premise, hyp: N3 if premise == REF else E4  # only REV entails
    r = engine._nli_score(ANS, REF)
    assert r.verdict == "entailment" and r.p_entailment == pytest.approx(P_E4, abs=1e-3)


def test_forward_contradiction_beats_reverse_entailment(engine, fake_models):
    _, ce = fake_models
    ce.logits = lambda premise, hyp: C4 if premise == REF else E4
    assert engine._nli_score(ANS, REF).verdict == "contradiction"


def test_nli_returns_none_without_a_model(engine, monkeypatch):
    monkeypatch.setattr(LogicEngine, "_get_ce_model", classmethod(lambda cls: None))
    assert engine._nli_score(ANS, REF) is None


def test_softmax_is_normalised_and_stable():
    p = LogicEngine._softmax([1000.0, 1001.0, 999.0])
    assert p.sum() == pytest.approx(1.0) and np.isfinite(p).all() and p.argmax() == 1


def test_lexical_score_edge_cases():
    assert LogicEngine._lexical_score("too short", REF) == 0.0  # < MIN_LEXICAL_WORDS
    assert LogicEngine._lexical_score(REF, REF) == pytest.approx(1.0)
    assert LogicEngine._lexical_score(REF.upper(), REF) == pytest.approx(1.0)
    assert LogicEngine._lexical_score("completely different words about something else", REF) < 0.7


@pytest.mark.parametrize(
    "score_, nli, needle",
    [
        (0.20, None, "does not align"),
        (0.50, None, "captures some"),
        (0.70, None, "aligns well"),
        (0.70, NLIResult(0.9, 0.05, 0.05), "correctly captures"),
        (0.40, NLIResult(0.9, 0.05, 0.05), "lacks some of the specific detail"),
        (0.05, NLIResult(0.05, 0.05, 0.90), "contradicts"),
        (0.30, NLIResult(0.10, 0.85, 0.05), "right topic"),  # bi >= 0.6, final < 0.5 (bi passed below)
        (0.70, NLIResult(0.10, 0.85, 0.05), "reasonable coverage"),
        (0.20, NLIResult(0.10, 0.85, 0.05), "weak logical alignment"),
    ],
)
def test_feedback_branches(score_, nli, needle):
    bi = 0.65 if needle == "right topic" else 0.3
    text = LogicEngine._build_feedback(score_, bi, 0.1, 1.0, nli)
    assert needle in text


def test_length_feedback_takes_priority():
    nli = NLIResult(0.9, 0.05, 0.05)
    assert "cut off" in LogicEngine._build_feedback(0.9, 0.9, 0.9, 0.5, nli)
    assert "longer than the reference" in LogicEngine._build_feedback(0.9, 0.9, 0.9, 2.0, nli)


# ------------------------------------------------ question loading and selection


def _engine_with_questions(db, tmp_path, rows, user=None, file=True):
    uid = user or db.create_user("u", "u@x.com", "pw")
    fid = seed_file(db, uid, questions=rows)
    return LogicEngine(db.db_path, uid, fid if file else None), uid, fid


def test_questions_load_with_difficulty_buckets(db, tmp_path):
    eng, _, _ = _engine_with_questions(
        db, tmp_path, [("Q1?", REF, "Easy"), ("Q2?", REF, "Medium"), ("Q3?", REF, "Hard")]
    )
    assert len(eng.questions) == 3
    assert {k: len(v) for k, v in eng.by_difficulty.items()} == {"easy": 1, "medium": 1, "hard": 1}


def test_select_prefers_requested_difficulty_and_skips_used(db, tmp_path):
    eng, _, _ = _engine_with_questions(db, tmp_path, [("Q1?", REF, "Easy"), ("Q2?", REF, "Hard")])
    easy = next(iter(eng.by_difficulty["easy"]))
    hard = next(iter(eng.by_difficulty["hard"]))
    assert eng.select_next_question("Easy", set()).id == easy
    assert eng.select_next_question("Hard", set()).id == hard
    # requested bucket exhausted -> falls back to anything unused
    assert eng.select_next_question("Easy", {easy}).id == hard
    assert eng.select_next_question("Easy", {easy, hard}) is None


def test_engine_scopes_by_file_or_by_user(db, tmp_path):
    uid = db.create_user("u", "u@x.com", "pw")
    f1 = seed_file(db, uid, questions=[("From file 1?", REF)])
    seed_file(db, uid, name="two.pdf", questions=[("From file 2?", REF)])
    assert [x.text for x in LogicEngine(db.db_path, uid, f1).questions.values()] == ["From file 1?"]
    assert len(LogicEngine(db.db_path, uid).questions) == 2


def test_engine_with_no_questions_is_empty(db):
    uid = db.create_user("u", "u@x.com", "pw")
    eng = LogicEngine(db.db_path, uid)
    assert eng.questions == {} and eng.select_next_question("Medium", set()) is None


# ---------------------------------------------------------------- InterviewSession


def _session(db, rows):
    uid = db.create_user("u", "u@x.com", "pw")
    fid = seed_file(db, uid, questions=rows)
    return InterviewSession("s1", uid, db.db_path, fid)


def test_session_walks_all_questions_then_terminates(db, fake_models):
    s = _session(db, [(f"Q{i}?", REF) for i in range(3)])
    assert s.start_interview() and s.state == InterviewState.IN_PROGRESS
    results = [s.evaluate_turn(REF) for _ in range(3)]
    assert [r["is_terminal"] for r in results] == [False, False, True]
    assert results[-1]["next_question"] is None
    assert s.state == InterviewState.TERMINAL
    assert "error" in s.evaluate_turn(REF)
    assert len(s.ctx.history) == 3


def test_session_with_no_questions_returns_none(db):
    uid = db.create_user("u", "u@x.com", "pw")
    assert InterviewSession("s", uid, db.db_path).start_interview() is None


def test_evaluate_turn_payload_shape(db, fake_models):
    s = _session(db, [("Q1?", REF), ("Q2?", REF)])
    s.start_interview()
    ev = s.evaluate_turn(REF)["evaluation"]
    assert set(ev) >= {
        "similarity",
        "bi_score",
        "lexical_score",
        "length_ratio",
        "confidence",
        "feedback",
        "grader",
        "nli_verdict",
        "nli_scores",
    }
    assert set(ev["nli_scores"]) == {"entailment", "neutral", "contradiction"}


def test_difficulty_ema_and_thresholds(db, fake_models):
    """EMA alpha 0.3 from 0.5: strong answers climb to Hard, weak ones fall to Easy."""
    bi, ce = fake_models
    s = _session(db, [(f"Q{i}?", REF) for i in range(4)])
    s.start_interview()

    ce.logits = E4  # verbatim answers -> similarity ≈ 1.0
    s.evaluate_turn(REF)
    assert s.ctx.difficulty_score == pytest.approx(0.3 * 1.0 + 0.7 * 0.5, abs=1e-3)  # 0.65
    assert s.ctx.difficulty_label == "Medium"
    s.evaluate_turn(REF)
    assert s.ctx.difficulty_score == pytest.approx(0.3 + 0.7 * 0.65, abs=1e-3)  # 0.755
    assert s.ctx.difficulty_label == "Hard"  # > 0.75


def test_difficulty_drops_to_easy_on_bad_answers(db, fake_models):
    bi, ce = fake_models
    bi.vectors = {REF: V_REF, "nonsense": [0.0, 1.0, 0.0]}  # orthogonal -> similarity 0
    s = _session(db, [(f"Q{i}?", REF) for i in range(4)])
    s.start_interview()
    s.evaluate_turn("nonsense")
    assert s.ctx.difficulty_score == pytest.approx(0.35)
    assert s.ctx.difficulty_label == "Medium"  # 0.35 is not < 0.35
    s.evaluate_turn("nonsense")
    assert s.ctx.difficulty_score == pytest.approx(0.245)
    assert s.ctx.difficulty_label == "Easy"


def test_fake_models_are_actually_used(fake_models):
    bi, ce = fake_models
    assert isinstance(bi, FakeBiEncoder) and isinstance(ce, FakeCrossEncoder)
    assert LogicEngine._get_bi_encoder() is bi and LogicEngine._get_ce_model() is ce


def test_difficulty_rule_uses_the_named_constants(db, fake_models, monkeypatch):
    bi, ce = fake_models
    monkeypatch.setattr(gl, "DIFFICULTY_HARD_ABOVE", 0.6)
    s = _session(db, [(f"Q{i}?", REF) for i in range(3)])
    s.start_interview()
    ce.logits = E4
    s.evaluate_turn(REF)  # score 0.65 > 0.6
    assert s.ctx.difficulty_label == "Hard"

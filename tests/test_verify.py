"""qp_pipeline.verify: provenance, support and question checks on small handmade chunks, plus the
wiring in EnrichmentManager. No models are loaded (the bge helpers are passed in as fakes)."""

import httpx
import pytest
from conftest import seed_file
from llm_stub import StubLLM
from qp_pipeline import Enricher, verify
from qp_pipeline.Enricher import EnrichmentManager, LLMClient, LLMUnavailable
from qp_pipeline.verify import VerifyConfig, locate_quote

CHUNK = (
    "The encoder is composed of a stack of N = 6 identical layers. Each layer has two sub-layers. "
    "The first is a multi-head self-attention mechanism, and the second is a simple, positionwise "
    "fully connected feed-forward network. To facilitate these residual connections, all sub-layers "
    "produce outputs of dimension d model = 512 ."
)
QUOTE = "The encoder is composed of a stack of N = 6 identical layers."


def ok(question, answer, quote=QUOTE, **kw):
    return verify.verify(question, answer, CHUNK, quote, **kw)


# ------------------------------------------------------------------------------ provenance


def test_exact_quote_is_snapped_to_the_chunk_sentence():
    assert locate_quote("composed of a stack of N = 6 identical", CHUNK) == QUOTE  # widened to the sentence


def test_quote_survives_spacing_and_punctuation_differences():
    assert locate_quote("dimension d model = 512.", CHUNK) == locate_quote("dimension d model = 512 .", CHUNK)
    assert locate_quote("dimension d model = 512.", CHUNK).endswith("512 .")  # the stored text is the chunk's own


def test_altered_quote_is_replaced_by_the_real_text_and_invented_quote_is_rejected():
    snapped = locate_quote("The encoder is composed of a stack of N = 8 identical layers and a decoder.", CHUNK)
    assert snapped is not None and "N = 6" in snapped and "N = 8" not in snapped  # never stored altered
    assert locate_quote("Transformers replace recurrence entirely with attention over the sequence.", CHUNK) is None


def test_long_quote_keeps_its_exact_span_instead_of_widening_past_three_sentences():
    cfg = VerifyConfig(max_quote_sentences=1)
    span = locate_quote("Each layer has two sub-layers. The first is a multi-head self-attention mechanism", CHUNK, cfg)
    assert span.startswith("Each layer") and span.endswith("mechanism")


# --------------------------------------------------------------------------------- support


def test_grounded_answer_passes():
    v = ok("How many identical layers are in the encoder?", "The encoder has a stack of N = 6 identical layers.")
    assert v.ok and v.quote == QUOTE


@pytest.mark.parametrize("answer", ["The encoder has N = 12 identical layers.", "Each layer has four sub-layers."])
def test_changed_number_is_rejected(answer):
    v = ok(
        "How many layers are in the encoder stack?" if "12" in answer else "How many sub-layers does each layer have?",
        answer,
    )
    assert not v.ok and "number" in v.reason


def test_number_words_and_ordinals_match_the_same_number():
    assert ok("How many sub-layers does each layer have?", "Each layer has two sub-layers.").ok
    assert ok("Which sub-layer comes first?", "The first sub-layer is a multi-head self-attention mechanism.").ok


def test_invented_sentence_is_rejected():
    v = ok(
        "What is the encoder made of?",
        "The encoder is a stack of identical layers. Training it requires specialised accelerator hardware and weeks of compute.",
    )
    assert not v.ok and "sentence" in v.reason


def test_swapped_technical_term_is_rejected_only_with_the_rarity_helper():
    answer = "Each layer has a multi-head self-attention mechanism and a positionwise ReLU tanh network."
    assert ok("What are the sub-layers of each layer?", answer).ok  # no helper, layer skipped
    assert not ok("What are the sub-layers of each layer?", answer, is_rare=lambda w: w in {"relu", "tanh"}).ok


def test_meta_commentary_and_latex_debris_do_not_count_as_new_words():
    v = ok(
        "How many identical layers are in the encoder?",
        "The encoder has N = 6 identical layers. This is explicitly stated in the source text \\sqrt .",
    )
    assert v.ok


def test_answer_made_only_of_numbers_and_symbols_is_judged_on_those():
    assert ok("What is the value of N for the encoder?", "N = 6.").ok
    assert not ok("What is the value of N for the encoder?", "N = 9.").ok


# ---------------------------------------------------------------------------------- question


def test_answer_that_repeats_the_question_is_rejected():
    v = ok("What does each layer of the encoder have?", "Each layer of the encoder has.")
    assert not v.ok and "restates" in v.reason


def test_how_many_needs_a_quantity():
    assert not ok("How many sub-layers does each layer have?", "Each layer has a sub-layer and a mechanism.").ok
    assert (
        ok("How many times are the values projected?", "h times.", quote=QUOTE).reason
        != "Question asks for a number; the answer gives none"
    )


def test_why_and_purpose_questions_need_a_reason():
    v = ok(
        "What is the purpose of the residual connections?",
        "The residual connections are used in the model.",
        quote="To facilitate these residual connections, all sub-layers produce outputs of dimension d model = 512 .",
    )
    assert not v.ok and "reason or purpose" in v.reason
    assert ok(
        "What is the purpose of the residual connections?",
        "To make all sub-layers produce outputs of dimension 512.",
        quote="To facilitate these residual connections, all sub-layers produce outputs of dimension d model = 512 .",
    ).ok


def test_off_topic_answer_is_rejected_by_the_similarity_helper():
    args = ("How many identical layers are in the encoder?", "The encoder has a stack of N = 6 identical layers.")
    assert ok(*args, similarity=lambda a, b: 0.9).ok
    v = ok(*args, similarity=lambda a, b: 0.2)
    assert not v.ok and "follow from the quote" in v.reason


# --------------------------------------------------------------------- EnrichmentManager


class Verdicts:
    """Stand-in verifier/validator that records what it was asked and answers from a script."""

    def __init__(self, ok=True, reason=""):
        self.ok, self.reason, self.calls = ok, reason, []

    def validate(self, question, answer, chunk, source_quote):
        self.calls.append((question, answer, source_quote))
        return self.ok, self.reason


def _run(db, *, verifier=None, validator=None, judge=False):
    fid = seed_file(db, questions=())
    with StubLLM() as stub:
        llm = LLMClient(stub.url, timeout=5, max_retries=0)
        mgr = EnrichmentManager(
            db_path=db.db_path, llm=llm, validator=validator or Verdicts(), verifier=verifier, judge=judge
        )
        mgr.enrich_single_file(fid)
    return fid


def test_quote_not_in_the_chunk_is_rejected_before_any_answer_is_written(db, monkeypatch):
    monkeypatch.setattr(verify, "locate_quote", lambda quote, chunk, cfg=None: None)
    checker = Verdicts()
    fid = _run(db, verifier=checker)
    assert checker.calls == []
    assert [r["reason"] for r in db.get_rejections_for_file(fid)] == ["Weak quote: not found in chunk"]


def test_the_stored_quote_is_the_verbatim_chunk_text(db, monkeypatch):
    monkeypatch.setattr(verify, "locate_quote", lambda quote, chunk, cfg=None: "VERBATIM CHUNK TEXT")
    checker = Verdicts()
    fid = _run(db, verifier=checker)
    assert checker.calls and checker.calls[0][2] == "VERBATIM CHUNK TEXT"
    assert [q["source_quote"] for q in db.get_questions_for_file(fid)] == ["VERBATIM CHUNK TEXT"]


def test_the_validator_is_built_only_when_something_needs_it(db, monkeypatch):
    built = []

    class Sentinel:
        def __init__(self):
            built.append(1)

        def validate(self, question, answer, chunk, source_quote):
            return True, ""

    monkeypatch.setattr(Enricher, "AnswerValidator", Sentinel)
    mgr = EnrichmentManager(db_path=db.db_path, llm=LLMClient("http://localhost:1/v1"), verifier=Verdicts())
    assert built == []  # prose-only runs never pay for the lexical / bge / NLI models
    assert mgr.validator is mgr.validator
    assert built == [1]


# ------------------------------------------------------------------ optional judge: Liquid AI D1


def _d1_response(supported, answers):
    return httpx.Response(
        200,
        json={
            "model": "d1:free",
            "answers": {
                "supported": {"type": "noul", "noul": supported},
                "answers_question": {"type": "noul", "noul": answers},
            },
            "usage": {"input_tokens": 100, "output_tokens": 0},
        },
    )


def _judge(handler, **kw):
    sleeps = []
    j = verify.D1Judge("test-key", transport=httpx.MockTransport(handler), sleep=sleeps.append, **kw)
    j.sleeps = sleeps
    return j


def test_d1_accepts_a_pair_when_both_probabilities_clear_the_threshold():
    seen = []

    def handler(request):
        seen.append(request)
        return _d1_response(0.99, 0.95)

    ok, reason = _judge(handler).check("What is N?", "N = 6.", "The encoder has N = 6 layers.")
    assert (ok, reason) == (True, "")
    req = seen[0]
    body = __import__("json").loads(req.content)
    assert req.headers["authorization"] == "Bearer test-key" and body["model"] == "d1:free"
    assert body["state"] == "SOURCE:\nThe encoder has N = 6 layers.\n\nQUESTION:\nWhat is N?\n\nANSWER:\nN = 6."
    assert set(body["questions"]) == {"supported", "answers_question"}
    assert all(q["type"] == "noul" for q in body["questions"].values())


def test_d1_rejects_with_the_reason_of_the_lower_probability():
    j = _judge(lambda r: _d1_response(0.02, 0.95))
    ok, reason = j.check("q", "a", "s")
    assert not ok and "not supported by the source" in reason and "p=0.02" in reason
    ok, reason = _judge(lambda r: _d1_response(0.95, 0.10)).check("q", "a", "s")
    assert not ok and "does not give what the question asks" in reason


def test_d1_threshold_is_configurable():
    assert _judge(lambda r: _d1_response(0.9, 0.9), threshold=0.95).check("q", "a", "s")[0] is False
    assert _judge(lambda r: _d1_response(0.9, 0.9), threshold=0.85).check("q", "a", "s")[0] is True


def test_d1_retries_rate_limits_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429) if len(calls) < 3 else _d1_response(0.99, 0.99)

    j = _judge(handler)
    assert j.check("q", "a", "s")[0] is True and len(calls) == 3 and j.sleeps == [1, 2]


def test_d1_gives_up_after_the_retries_with_judge_unavailable():
    j = _judge(lambda r: httpx.Response(503), retries=3)
    with pytest.raises(verify.JudgeUnavailable, match="3 attempts"):
        j.check("q", "a", "s")
    assert len(j.sleeps) == 3


def test_d1_network_failure_is_judge_unavailable():
    def handler(request):
        raise httpx.ConnectError("boom")

    with pytest.raises(verify.JudgeUnavailable, match="network error"):
        _judge(handler, retries=2).check("q", "a", "s")


def test_d1_bad_key_fails_at_once_without_retrying():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401)

    with pytest.raises(verify.JudgeUnavailable, match="LIQUID_API_KEY"):
        _judge(handler).check("q", "a", "s")
    assert len(calls) == 1


def test_d1_unusable_request_keeps_the_deterministic_verdict():
    assert _judge(lambda r: httpx.Response(400, text="too long")).check("q", "a", "s") == (True, "")


def test_d1_check_many_keeps_the_order():
    j = _judge(lambda r: _d1_response(0.99, 0.99) if b"good" in r.content else _d1_response(0.01, 0.99))
    out = j.check_many([("q", "good answer", "s"), ("q", "bad answer", "s"), ("q", "good again", "s")])
    assert [ok for ok, _ in out] == [True, False, True]


@pytest.mark.parametrize("env", [{}, {"QP_VERIFY_JUDGE": ""}, {"QP_VERIFY_JUDGE": "off"}, {"QP_VERIFY_JUDGE": "none"}])
def test_the_judge_is_off_unless_asked_for(env):
    assert verify.judge_from_env(env) is None


def test_judge_from_env_builds_d1_and_checks_its_settings():
    j = verify.judge_from_env({"QP_VERIFY_JUDGE": "D1", "LIQUID_API_KEY": "k", "QP_D1_THRESHOLD": "0.9"})
    assert isinstance(j, verify.D1Judge) and j.threshold == 0.9
    assert (
        verify.judge_from_env({"QP_VERIFY_JUDGE": "d1", "LIQUID_API_KEY": "k"}).threshold == verify.D1_DEFAULT_THRESHOLD
    )
    with pytest.raises(ValueError, match="LIQUID_API_KEY"):
        verify.judge_from_env({"QP_VERIFY_JUDGE": "d1"})
    with pytest.raises(ValueError, match="unknown QP_VERIFY_JUDGE"):
        verify.judge_from_env({"QP_VERIFY_JUDGE": "gpt"})


class FakeJudge:
    name = "fake"

    def __init__(self, verdict=(True, ""), raises=None):
        self.verdict, self.raises, self.calls = verdict, raises, []

    def check_many(self, items):
        self.calls.append(list(items))
        if self.raises:
            raise self.raises
        return [self.verdict for _ in items]


def test_a_judge_veto_moves_the_pair_to_the_rejections(db):
    judge = FakeJudge((False, "D1 judge: answer does not give what the question asks (p=0.04)"))
    fid = _run(db, verifier=Verdicts(), judge=judge)
    assert db.get_questions_for_file(fid) == []
    assert [r["reason"] for r in db.get_rejections_for_file(fid)] == [
        "D1 judge: answer does not give what the question asks (p=0.04)"
    ]
    ((question, answer, source),) = judge.calls[0]
    assert question and answer and "Mitosis" in source  # the chunk text is what is sent


def test_the_judge_keeps_pairs_it_accepts(db):
    fid = _run(db, verifier=Verdicts(), judge=FakeJudge())
    assert len(db.get_questions_for_file(fid)) == 1 and db.get_rejections_for_file(fid) == []


def test_the_judge_only_sees_pairs_that_passed_the_verifier(db):
    judge = FakeJudge()
    fid = _run(db, verifier=Verdicts(ok=False, reason="no"), judge=judge)
    assert judge.calls == [] and len(db.get_rejections_for_file(fid)) == 1


def test_no_judge_means_no_calls_even_with_one_in_the_environment(db, monkeypatch):
    monkeypatch.setenv("QP_VERIFY_JUDGE", "d1")
    monkeypatch.setenv("LIQUID_API_KEY", "k")
    mgr = EnrichmentManager(
        db_path=db.db_path, llm=LLMClient("http://localhost:1/v1"), validator=Verdicts(), judge=False
    )
    assert mgr.judge is None
    assert isinstance(
        EnrichmentManager(db_path=db.db_path, llm=LLMClient("http://localhost:1/v1"), validator=Verdicts()).judge,
        verify.D1Judge,
    )


def test_a_judge_outage_aborts_the_file_and_leaves_it_pending(db):
    fid = seed_file(db, questions=())
    with StubLLM() as stub:
        mgr = EnrichmentManager(
            db_path=db.db_path,
            llm=LLMClient(stub.url, timeout=5, max_retries=0),
            validator=Verdicts(),
            judge=FakeJudge(raises=verify.JudgeUnavailable("D1 is not responding")),
        )
        with pytest.raises(LLMUnavailable, match="D1 is not responding"):
            mgr.enrich_single_file(fid)
    assert db.get_rejections_for_file(fid) == [] and db.get_questions_for_file(fid) == []
    assert fid in db.get_pending_files()

"""qp_pipeline.verify: provenance, support and question checks on small handmade chunks, plus the
wiring in EnrichmentManager. No models are loaded (the bge helpers are passed in as fakes)."""

import pytest
from conftest import seed_file
from llm_stub import StubLLM
from qp_pipeline import verify
from qp_pipeline.Enricher import EnrichmentManager, LLMClient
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
    v = ok("How many layers are in the encoder stack?" if "12" in answer else "How many sub-layers does each layer have?", answer)
    assert not v.ok and "number" in v.reason


def test_number_words_and_ordinals_match_the_same_number():
    assert ok("How many sub-layers does each layer have?", "Each layer has two sub-layers.").ok
    assert ok("Which sub-layer comes first?", "The first sub-layer is a multi-head self-attention mechanism.").ok


def test_invented_sentence_is_rejected():
    v = ok("What is the encoder made of?",
           "The encoder is a stack of identical layers. Training it requires specialised accelerator hardware and weeks of compute.")
    assert not v.ok and "sentence" in v.reason


def test_swapped_technical_term_is_rejected_only_with_the_rarity_helper():
    answer = "Each layer has a multi-head self-attention mechanism and a positionwise ReLU tanh network."
    assert ok("What are the sub-layers of each layer?", answer).ok  # no helper, layer skipped
    assert not ok("What are the sub-layers of each layer?", answer, is_rare=lambda w: w in {"relu", "tanh"}).ok


def test_meta_commentary_and_latex_debris_do_not_count_as_new_words():
    v = ok("How many identical layers are in the encoder?",
           "The encoder has N = 6 identical layers. This is explicitly stated in the source text \\sqrt .")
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
    assert ok("How many times are the values projected?", "h times.", quote=QUOTE).reason != "Question asks for a number; the answer gives none"


def test_why_and_purpose_questions_need_a_reason():
    v = ok("What is the purpose of the residual connections?", "The residual connections are used in the model.",
           quote="To facilitate these residual connections, all sub-layers produce outputs of dimension d model = 512 .")
    assert not v.ok and "reason or purpose" in v.reason
    assert ok("What is the purpose of the residual connections?", "To make all sub-layers produce outputs of dimension 512.",
              quote="To facilitate these residual connections, all sub-layers produce outputs of dimension d model = 512 .").ok


def test_off_topic_answer_is_rejected_by_the_similarity_helper():
    args = ("How many identical layers are in the encoder?", "The encoder has a stack of N = 6 identical layers.")
    assert ok(*args, similarity=lambda a, b: 0.9).ok
    v = ok(*args, similarity=lambda a, b: 0.2)
    assert not v.ok and "follow from the quote" in v.reason


# ------------------------------------------------------------------------- the LLM judge


def test_judge_reads_the_verdict_from_the_text_even_with_stray_braces():
    class Fake(LLMClient):
        def _chat(self, sys_prompt, user_prompt, answer_tokens):
            return '```json {"answers_question": false, "unsupported": [], "supported": true} } ```'

    assert Fake("http://localhost:1/v1").judge_pair("q", "a", "quote") == {"answers_question": False, "supported": True}


def test_judge_returns_none_when_the_reply_has_no_verdict():
    class Fake(LLMClient):
        def _chat(self, sys_prompt, user_prompt, answer_tokens):
            return "I cannot tell."

    assert Fake("http://localhost:1/v1").judge_pair("q", "a", "quote") is None


# --------------------------------------------------------------------- EnrichmentManager


class Verdicts:
    """Stand-in verifier/validator that records what it was asked and answers from a script."""

    def __init__(self, ok=True, reason=""):
        self.ok, self.reason, self.calls = ok, reason, []

    def validate(self, question, answer, chunk, source_quote):
        self.calls.append((question, answer, source_quote))
        return self.ok, self.reason


def _run(db, *, verifier=None, validator=None, verify_llm=False, judge=None):
    fid = seed_file(db, questions=())
    with StubLLM() as stub:
        llm = LLMClient(stub.url, timeout=5, max_retries=0)
        if judge is not None:
            llm.judge_pair = judge
        mgr = EnrichmentManager(db_path=db.db_path, llm=llm, validator=validator or Verdicts(), verifier=verifier,
                                verify_llm=verify_llm)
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


def test_judge_can_reject_a_pair_and_is_off_by_default(db):
    judge = lambda q, a, quote: {"answers_question": False, "supported": True}
    fid = _run(db, verifier=Verdicts(), verify_llm=True, judge=judge)
    assert [r["reason"] for r in db.get_rejections_for_file(fid)] == ["LLM judge: answer does not answer the question"]
    assert db.get_questions_for_file(fid) == []


def test_judge_is_not_called_unless_enabled(db):
    def judge(q, a, quote):
        raise AssertionError("judge must not run")

    fid = _run(db, verifier=Verdicts(), verify_llm=False, judge=judge)
    assert len(db.get_questions_for_file(fid)) == 1


def test_an_unparsable_judge_reply_leaves_the_pair_accepted(db):
    fid = _run(db, verifier=Verdicts(), verify_llm=True, judge=lambda q, a, quote: None)
    assert len(db.get_questions_for_file(fid)) == 1


def test_env_var_enables_the_judge(monkeypatch, db):
    monkeypatch.setenv("QP_VERIFY_LLM", "1")
    assert EnrichmentManager(db_path=db.db_path, llm=LLMClient("http://localhost:1/v1"), validator=Verdicts()).verify_llm
    monkeypatch.delenv("QP_VERIFY_LLM")
    assert not EnrichmentManager(db_path=db.db_path, llm=LLMClient("http://localhost:1/v1"), validator=Verdicts()).verify_llm

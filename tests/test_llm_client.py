"""Task 2.6: the LLM client fails fast, separates 'server down' from 'bad output', and never
turns an outage into rejection rows. Uses a real (local) HTTP server, see llm_stub.py."""

import logging
import os
import socket
import subprocess
import sys
import time

import pytest
from conftest import seed_file
from llm_stub import ANSWER, QUOTE, StubLLM
from qp_pipeline import Enricher
from qp_pipeline.Enricher import EnrichmentManager, LLMClient, LLMUnavailable


class AcceptAll:
    """Stand-in for AnswerValidator (no models needed)."""

    def validate(self, question, answer, chunk, source_quote):
        return True, "ok"


def client_for(stub, timeout=0.6, retries=0):
    return LLMClient(stub.url, timeout=timeout, max_retries=retries)


def manager(db, stub, timeout=0.6, retries=0):
    return EnrichmentManager(db_path=db.db_path, llm=client_for(stub, timeout, retries), validator=AcceptAll())


def dead_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}/v1"  # nothing listens here


@pytest.fixture
def file_with_chunk(db):
    return seed_file(db, questions=())  # one usable, unprocessed chunk


def _counts(db, fid):
    return {
        "rejections": len(db.get_rejections_for_file(fid)),
        "questions": len(db.get_questions_for_file(fid)),
        "enrichments": sum(1 for c in db.get_chunk_ids_for_file(fid) if db_has_enrichment(db, c)),
        "pending": fid in db.get_pending_files(),
    }


def db_has_enrichment(db, chunk_id):
    with db._connection() as con:
        return con.execute("SELECT 1 FROM chunk_enrichments WHERE chunk_id = ?", (chunk_id,)).fetchone() is not None


# ------------------------------------------------------------------ configuration


def test_defaults_are_tighter_than_the_openai_library(monkeypatch):
    c = LLMClient("http://localhost:1/v1")
    assert c.client.max_retries == 1  # library default: 2
    assert c.client.timeout.read == Enricher.LLM_TIMEOUT_S == 120  # library default: 600
    assert c.client.timeout.connect == 5.0


def test_timeout_comes_from_the_environment():
    # A subprocess: the value is read at import time, and reloading Enricher here would create a
    # second LLMUnavailable class and break every other test in this module.
    out = subprocess.run(
        [sys.executable, "-c", "from qp_pipeline import Enricher; print(Enricher.LLM_TIMEOUT_S)"],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "LLM_TIMEOUT_S": "33"},
    )
    assert out.stdout.strip().splitlines()[-1] == "33.0", out.stderr[-500:]


@pytest.mark.parametrize("budget, expected_extra", [(4096, 4096), (0, 0), (-1, Enricher.UNLIMITED_REASONING_CAP)])
def test_every_request_allows_reasoning_budget_plus_the_answer(monkeypatch, budget, expected_extra):
    monkeypatch.setattr(Enricher, "REASONING_BUDGET", budget)
    with StubLLM() as stub:
        llm = client_for(stub)
        llm.generate_metadata("chunk text", "ctx", estimated_tokens=100)
        llm.generate_question_candidates({"content": QUOTE, "estimated_tokens": 60, "content_type": "prose"}, "ctx")
        llm.generate_reference_answer("Q?", QUOTE, QUOTE)
    by_kind = {}
    for req in stub.chat_requests():
        from llm_stub import _kind

        by_kind.setdefault(_kind(req), set()).add(req["max_tokens"])
    assert by_kind["metadata"] == {expected_extra + Enricher.METADATA_ANSWER_TOKENS}
    assert by_kind["questions"] == {expected_extra + Enricher.QUESTIONS_ANSWER_TOKENS}
    assert by_kind["answer"] == {expected_extra + Enricher.REFERENCE_ANSWER_TOKENS}
    assert len(stub.chat_requests()) == 5  # 1 metadata + 3 difficulty levels + 1 answer


def test_the_reasoning_budget_leaves_room_for_the_answer_by_default():
    # the old hard-coded max_tokens=500 was smaller than the 4096-token thinking budget
    assert LLMClient._max_tokens(Enricher.REFERENCE_ANSWER_TOKENS) >= 4096 + 500


# ---------------------------------------------------------- transport vs bad output


def test_a_hung_server_raises_instead_of_waiting_ten_minutes():
    with StubLLM(mode="hang", hang_seconds=5) as stub:
        started = time.monotonic()
        with pytest.raises(LLMUnavailable, match="unreachable or too slow"):
            client_for(stub, timeout=0.5).generate_metadata("t", "c", estimated_tokens=100)
        assert time.monotonic() - started < 3


def test_a_retry_is_attempted_once_then_the_error_surfaces():
    with StubLLM(mode="hang", hang_seconds=5) as stub:
        started = time.monotonic()
        with pytest.raises(LLMUnavailable):
            client_for(stub, timeout=0.4, retries=1).generate_metadata("t", "c", estimated_tokens=100)
        assert len(stub.chat_requests()) == 2  # original + max_retries=1
        assert time.monotonic() - started < 4


def test_connection_refused_raises():
    with pytest.raises(LLMUnavailable):
        LLMClient(dead_url(), timeout=1, max_retries=0).generate_reference_answer("Q?", "c")


@pytest.mark.parametrize("mode", ["500", "503", "429"])
def test_server_errors_and_overload_raise(mode):
    with StubLLM(mode=mode) as stub, pytest.raises(LLMUnavailable):
        client_for(stub).generate_metadata("t", "c", estimated_tokens=100)


def test_a_400_is_the_requests_problem_not_an_outage():
    with StubLLM(mode="400") as stub:
        llm = client_for(stub)
        assert llm.generate_metadata("t", "c", estimated_tokens=100) == {}
        assert llm.generate_reference_answer("Q?", "c") == ""


def test_garbage_output_is_an_empty_result_not_an_exception():
    with StubLLM(mode="garbage") as stub:
        llm = client_for(stub)
        assert llm.generate_metadata("t", "c", estimated_tokens=100) == {}
        assert llm.generate_reference_answer("Q?", "c")  # prose is a legitimate answer


def test_only_message_content_is_parsed_not_reasoning_content():
    with StubLLM(mode="reasoning") as stub:  # valid JSON only in reasoning_content
        llm = client_for(stub)
        assert llm.generate_metadata("t", "c", estimated_tokens=100) == {}
        assert llm.generate_reference_answer("Q?", "c") == ""


def test_inline_think_blocks_are_stripped():
    with StubLLM(mode="inline_think") as stub:
        llm = client_for(stub)
        assert llm.generate_metadata("t", "c", estimated_tokens=100)["tags"] == ["mitosis"]
        assert llm.generate_reference_answer("Q?", "c") == ANSWER


def test_a_truncated_think_block_yields_nothing():
    with StubLLM(mode="truncated_think") as stub:
        assert client_for(stub).generate_metadata("t", "c", estimated_tokens=100) == {}


def test_hitting_max_tokens_is_logged(caplog):
    with StubLLM(mode="length") as stub, caplog.at_level(logging.WARNING, logger="Enricher"):
        assert client_for(stub).generate_reference_answer("Q?", "c") == ""
    assert any("hit max_tokens" in r.message for r in caplog.records)


def test_health_check(monkeypatch):
    monkeypatch.setattr(Enricher, "LLM_HEALTH_TIMEOUT_S", 0.5)
    with StubLLM() as stub:
        client_for(stub).check_health()
    with StubLLM(models_mode="503") as stub, pytest.raises(LLMUnavailable):
        client_for(stub).check_health()
    with StubLLM(models_mode="hang", hang_seconds=4) as stub:
        started = time.monotonic()
        with pytest.raises(LLMUnavailable):
            client_for(stub, timeout=60).check_health()  # bounded by the probe's own timeout, not the client's
        assert time.monotonic() - started < 3
    with pytest.raises(LLMUnavailable):
        LLMClient(dead_url()).check_health()


def test_latency_and_token_usage_are_tracked():
    with StubLLM() as stub:
        llm = client_for(stub)
        llm.generate_metadata("t", "c", estimated_tokens=100)
        llm.generate_reference_answer("Q?", "c")
    assert llm.stats["calls"] == 2 and llm.stats["seconds"] > 0
    assert (llm.stats["prompt_tokens"], llm.stats["completion_tokens"]) == (200, 100)
    llm.reset_stats()
    assert llm.stats["calls"] == 0


# ------------------------------------------------------- enrichment behaviour


def test_hung_server_aborts_the_file_leaving_no_rejections_and_the_file_pending(db, file_with_chunk):
    with StubLLM(mode="hang", hang_seconds=5) as stub:
        with pytest.raises(LLMUnavailable):
            manager(db, stub).enrich_single_file(file_with_chunk)
    assert _counts(db, file_with_chunk) == {"rejections": 0, "questions": 0, "enrichments": 0, "pending": True}


def test_server_dying_mid_chunk_leaves_the_chunk_pending(db, file_with_chunk):
    """Metadata succeeded, the question call fails: the half-done enrichment row must not make
    the chunk look attempted (which would silently drop it from every future run)."""
    with StubLLM(chat_modes={"questions": "500"}) as stub:
        with pytest.raises(LLMUnavailable):
            manager(db, stub).enrich_single_file(file_with_chunk)
    assert _counts(db, file_with_chunk) == {"rejections": 0, "questions": 0, "enrichments": 0, "pending": True}


def test_server_dying_during_pass_two_leaves_no_partial_rows(db, file_with_chunk):
    with StubLLM(chat_modes={"answer": "503"}) as stub:
        with pytest.raises(LLMUnavailable):
            manager(db, stub).enrich_single_file(file_with_chunk)
    assert _counts(db, file_with_chunk) == {"rejections": 0, "questions": 0, "enrichments": 0, "pending": True}


def test_health_is_checked_before_any_chunk_work(db, file_with_chunk):
    with StubLLM(models_mode="503") as stub:
        with pytest.raises(LLMUnavailable):
            manager(db, stub).enrich_single_file(file_with_chunk)
        assert stub.chat_requests() == []
    assert _counts(db, file_with_chunk)["pending"] is True


def test_garbage_metadata_is_recorded_as_a_rejection(db, file_with_chunk):
    with StubLLM(mode="garbage") as stub:
        manager(db, stub).enrich_single_file(file_with_chunk)  # no exception
    counts = _counts(db, file_with_chunk)
    assert counts["rejections"] == 1 and counts["questions"] == 0 and counts["pending"] is False
    assert db.get_rejections_for_file(file_with_chunk)[0]["reason"] == "Metadata generation failed"


def test_unusable_pass_two_output_is_recorded_per_question(db, file_with_chunk):
    with StubLLM(chat_modes={"answer": "reasoning"}) as stub:  # empty content -> "Pass 2 refused"
        manager(db, stub).enrich_single_file(file_with_chunk)
    (rej,) = db.get_rejections_for_file(file_with_chunk)
    assert rej["reason"] == "Pass 2 refused"


def test_a_healthy_server_produces_questions(db, file_with_chunk):
    with StubLLM() as stub:
        manager(db, stub).enrich_single_file(file_with_chunk)
    counts = _counts(db, file_with_chunk)
    assert counts["questions"] == 1 and counts["rejections"] == 0 and counts["pending"] is False
    (q,) = db.get_questions_for_file(file_with_chunk)
    assert q["question_text"] == "What does mitosis produce?" and q["answer_text"] == ANSWER


def test_a_bad_400_on_one_chunk_is_a_rejection_not_an_abort(db, file_with_chunk):
    with StubLLM(mode="400") as stub:
        manager(db, stub).enrich_single_file(file_with_chunk)
    assert _counts(db, file_with_chunk)["rejections"] == 1


def test_each_chunk_logs_latency_and_tokens(db, file_with_chunk, caplog):
    with StubLLM() as stub, caplog.at_level(logging.INFO, logger="Enricher"):
        manager(db, stub).enrich_single_file(file_with_chunk)
    line = next(r.message for r in caplog.records if "LLM call(s)" in r.message)
    assert "5 LLM call(s)" in line and "tokens in/out 500/250" in line


def test_run_stops_when_the_server_is_down_and_files_stay_pending(db):
    files = [seed_file(db, questions=(), name=f"{i}.pdf") for i in range(2)]
    with StubLLM(models_mode="503") as stub:
        manager(db, stub).run()  # returns instead of crashing or spinning
    assert set(db.get_pending_files()) == set(files)
    assert all(len(db.get_rejections_for_file(f)) == 0 for f in files)


def test_run_processes_files_when_healthy(db):
    files = [seed_file(db, questions=(), name=f"{i}.pdf") for i in range(2)]
    with StubLLM() as stub:
        manager(db, stub).run()
    assert db.get_pending_files() == []
    assert all(len(db.get_questions_for_file(f)) == 1 for f in files)


# ------------------------------------------------------------- the API's view


def _run_task(app_env, monkeypatch, manager_cls):
    lines = []
    monkeypatch.setattr(app_env, "emit", lambda message, user_id=None: lines.append((message, user_id)))
    monkeypatch.setattr(app_env, "_ensure_llama_running", lambda: True)
    monkeypatch.setattr(app_env, "EnrichmentManager", manager_cls)

    class Indexer:
        called = False

        def index_file(self, file_id):
            Indexer.called = True

    monkeypatch.setattr(app_env, "VectorIndexer", Indexer)
    app_env._enriching_files.add("f1")
    app_env.run_enrichment_task("f1", "user-1")
    return lines, Indexer


def test_llm_outage_is_reported_clearly_and_skips_indexing(app_env, monkeypatch):
    class Down:
        def enrich_single_file(self, file_id):
            raise LLMUnavailable("timed out after 120s")

    lines, indexer = _run_task(app_env, monkeypatch, Down)
    msg, scope = next(entry for entry in lines if "unavailable" in entry[0])
    assert msg.startswith("[ERROR]") and "Generate again" in msg and "timed out" in msg
    assert scope == "user-1"  # only the requesting user sees it
    assert indexer.called is False
    assert "f1" not in app_env._enriching_files and app_env._active_enrichments == 0


def test_other_failures_still_report_as_enrichment_failed(app_env, monkeypatch):
    class Broken:
        def enrich_single_file(self, file_id):
            raise ValueError("boom")

    lines, _ = _run_task(app_env, monkeypatch, Broken)
    assert any("Enrichment failed" in m and "boom" in m and scope == "user-1" for m, scope in lines)

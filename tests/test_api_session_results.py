"""Task 2.4: interview results are stored, survive restarts / TTL expiry, and are owner-checked."""

import asyncio
import json
from datetime import datetime

import pytest
from conftest import seed_file

REF1 = "Light energy is converted into chemical energy stored in glucose."
REF2 = "Mitosis divides one cell into two genetically identical daughter cells."
REF3 = "Chlorophyll absorbs light and splits water, releasing oxygen as a by-product."


@pytest.fixture
def scene(app_env, client, users):
    uid, headers = users.create("alice")
    fid = seed_file(app_env.db, uid, questions=[("Q1?", REF1), ("Q2?", REF2), ("Q3?", REF3)])
    started = client.post("/api/interview/start", headers=headers, json={"file_id": fid}).json()

    class S:
        pass

    s = S()
    s.uid, s.headers, s.fid, s.sid, s.main, s.client = uid, headers, fid, started["session_id"], app_env, client
    s.answer = lambda text="my answer": client.post(
        "/api/interview/evaluate", headers=headers, json={"session_id": s.sid, "user_answer": text}
    )
    s.summary = lambda sid=None, h=None: client.get(f"/api/interview/{sid or s.sid}/summary", headers=h or headers)
    return s


def _stored(s):
    return s.main.db.get_session_result(s.sid)


# ------------------------------------------------------------------- saving


def test_nothing_is_stored_before_the_first_answer(scene):
    assert _stored(scene) is None


def test_results_are_saved_after_every_answer(scene):
    scene.answer("first")
    row = _stored(scene)
    assert (row["user_id"], row["questions_attempted"]) == (scene.uid, 1)
    scene.answer("second")
    assert _stored(scene)["questions_attempted"] == 2  # upserted, not duplicated
    assert len(scene.main.db.get_session_results_for_user(scene.uid)) == 1


def test_stored_history_has_a_version_header_and_per_question_fields(scene):
    scene.answer("Photosynthesis makes glucose")
    h = _stored(scene)["history"]
    assert h["v"] == 1 and h["file_id"] == scene.fid
    (q,) = h["questions"]
    assert set(q) == {
        "question_id",
        "question_text",
        "user_answer",
        "reference_answer",
        "similarity",
        "confidence",
        "feedback",
        "timestamp",
    }
    assert q["user_answer"] == "Photosynthesis makes glucose"
    assert q["question_text"] in ("Q1?", "Q2?", "Q3?")
    assert q["reference_answer"] in (REF1, REF2, REF3)
    assert 0.0 <= q["similarity"] <= 1.0
    datetime.fromisoformat(q["timestamp"])


def test_start_time_is_recorded_and_precedes_the_end_time(scene):
    scene.answer()
    row = _stored(scene)
    assert datetime.fromisoformat(row["start_time"]) <= datetime.fromisoformat(row["end_time"])
    assert row["start_time"] == scene.main.active_sessions[scene.sid].start_time


def test_terminal_state_is_saved(scene):
    for _ in range(3):
        last = scene.answer().json()
    assert last["is_terminal"]
    row = _stored(scene)
    assert row["questions_attempted"] == 3 and len(row["history"]["questions"]) == 3


def test_average_and_difficulty_are_stored_as_columns(scene):
    scene.answer(REF1 + " " + REF2)
    scene.answer("nonsense")
    live = scene.main.active_sessions[scene.sid]
    row = _stored(scene)
    sims = [t.similarity for t in live.ctx.history]
    assert row["average_score"] == pytest.approx(sum(sims) / 2)
    assert row["final_difficulty"] == live.ctx.difficulty_label


def test_delete_saves_the_final_state_and_frees_memory(scene):
    scene.answer()
    with scene.main.db._connection() as con:  # pretend the last save was long ago
        con.execute("UPDATE session_results SET end_time = '2000-01-01T00:00:00+00:00'")
    assert scene.client.delete(f"/api/interview/{scene.sid}", headers=scene.headers).status_code == 200
    assert scene.sid not in scene.main.active_sessions
    row = _stored(scene)
    assert row["questions_attempted"] == 1 and row["end_time"] > "2020"  # refreshed by DELETE


def test_deleting_a_session_without_answers_stores_nothing(scene):
    scene.client.delete(f"/api/interview/{scene.sid}", headers=scene.headers)
    assert _stored(scene) is None


def test_ttl_pruning_saves_before_dropping(scene):
    scene.answer()
    scene.main._session_last_active[scene.sid] = 0  # long expired
    # simulate a row that was never saved by another route: remove it, then let the pruner save it
    with scene.main.db._connection() as con:
        con.execute("DELETE FROM session_results")
    assert asyncio.run(scene.main._prune_expired_sessions()) == 1
    assert scene.sid not in scene.main.active_sessions
    assert _stored(scene)["questions_attempted"] == 1


def test_a_storage_failure_never_breaks_the_answer(scene, monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(scene.main.db, "save_session_result", boom)
    res = scene.answer()
    assert res.status_code == 200 and res.json()["evaluation"]


# ------------------------------------------------------------------ reading


def test_summary_shape_matches_what_the_session_page_reads(scene):
    scene.answer("my answer")
    body = scene.summary().json()
    assert {"questions_attempted", "average_similarity", "final_difficulty", "detailed_history"} <= set(body)
    (item,) = body["detailed_history"]
    for key in ("question_text", "user_answer", "reference_answer", "similarity", "feedback"):
        assert key in item, key  # session.html renders all of these


def test_summary_survives_a_server_restart(scene):
    scene.answer("first")
    scene.answer("second")
    before = scene.summary().json()

    scene.main.active_sessions.clear()  # what a restart does to in-memory state
    scene.main._session_last_active.clear()
    after = scene.summary()

    assert after.status_code == 200
    body = after.json()
    assert body["questions_attempted"] == 2
    assert body["detailed_history"] == before["detailed_history"]
    assert body["average_similarity"] == before["average_similarity"]
    assert body["final_difficulty"] == before["final_difficulty"]


def test_summary_survives_ttl_expiry_and_ending(scene):
    scene.answer()
    scene.client.delete(f"/api/interview/{scene.sid}", headers=scene.headers)
    assert scene.summary().json()["questions_attempted"] == 1


def test_another_user_gets_404_for_stored_and_live_sessions(scene, users):
    _, other = users.create("mallory")
    scene.answer()
    assert scene.summary(h=other).status_code == 404  # live
    scene.main.active_sessions.clear()
    assert scene.summary(h=other).status_code == 404  # stored
    assert scene.summary().status_code == 200


def test_unknown_or_unsaved_sessions_are_404(scene):
    assert scene.summary("does-not-exist").status_code == 404
    scene.main.active_sessions.clear()  # never answered -> nothing stored
    assert scene.summary().status_code == 404


def test_summary_requires_authentication(scene):
    scene.answer()
    assert scene.client.get(f"/api/interview/{scene.sid}/summary").status_code == 401


# ------------------------------------------------------------------ history


def test_history_lists_own_sessions_newest_first(scene, app_env, users):
    other_uid, other_headers = users.create("bob")
    db = app_env.db
    db.save_session_result(
        "old", scene.uid, "2026-01-01T09:00:00+00:00", "2026-01-01T09:10:00+00:00", 3, 0.5, "Easy", "{}"
    )
    db.save_session_result(
        "new", scene.uid, "2026-03-01T09:00:00+00:00", "2026-03-01T09:10:00+00:00", 5, 0.83333, "Hard", "{}"
    )
    db.save_session_result(
        "bobs", other_uid, "2026-02-01T09:00:00+00:00", "2026-02-01T09:10:00+00:00", 1, 0.1, "Easy", "{}"
    )

    body = scene.client.get("/api/interview/history", headers=scene.headers).json()
    assert [s["session_id"] for s in body["sessions"]] == ["new", "old"]
    first = body["sessions"][0]
    assert first == {
        "session_id": "new",
        "start_time": "2026-03-01T09:00:00+00:00",
        "end_time": "2026-03-01T09:10:00+00:00",
        "questions_attempted": 5,
        "average_similarity": 0.833,
        "final_difficulty": "Hard",
    }
    bobs = scene.client.get("/api/interview/history", headers=other_headers).json()["sessions"]
    assert [s["session_id"] for s in bobs] == ["bobs"]


def test_history_includes_a_session_once_it_has_answers(scene):
    assert scene.client.get("/api/interview/history", headers=scene.headers).json() == {"sessions": []}
    scene.answer()
    (entry,) = scene.client.get("/api/interview/history", headers=scene.headers).json()["sessions"]
    assert entry["session_id"] == scene.sid and entry["questions_attempted"] == 1
    assert "detailed_history" not in entry  # the list stays small


def test_history_requires_authentication(client):
    assert client.get("/api/interview/history").status_code == 401


def test_history_route_does_not_shadow_session_routes(scene):
    assert scene.client.get(f"/api/interview/{scene.sid}/status", headers=scene.headers).status_code == 200


# ---------------------------------------------------------------- DB layer


def test_list_session_summaries_limit_and_order(db):
    uid = db.create_user("a", "a@x.com", "pw")
    for i in range(5):
        db.save_session_result(f"s{i}", uid, "t", f"2026-01-0{i + 1}", i, 0.1 * i, "Easy", json.dumps({"v": 1}))
    rows = db.list_session_summaries(uid, limit=3)
    assert [r["session_id"] for r in rows] == ["s4", "s3", "s2"]
    assert all("history_json" not in r for r in rows)
    assert db.list_session_summaries("nobody") == []

import io

import pytest
from conftest import FakeIndexer, seed_file

REF = "Light energy is converted into chemical energy stored in glucose."
REF2 = "Mitosis divides one cell into two genetically identical cells."


@pytest.fixture
def alice(users):
    return users.create("alice")


# ---------------------------------------------------------------------- upload


def test_ingest_hands_the_callers_id_to_the_background_task(app_env, client, alice, monkeypatch):
    uid, headers = alice
    calls = []
    monkeypatch.setattr(app_env, "run_ingestion_task", lambda path, user_id, sha256=None: calls.append((path, user_id)))
    res = client.post(
        "/api/files/ingest",
        headers=headers,
        files={"file": ("../../etc/notes.pdf", io.BytesIO(b"%PDF-1.7 x"), "application/pdf")},
    )
    assert res.status_code == 200 and res.json()["status"] == "processing"
    ((path, user_id),) = calls
    assert user_id == uid
    assert path.parent == app_env.DATA_DIR and path.name.endswith("_notes.pdf")  # no path traversal
    assert res.json()["filename"] == "notes.pdf"


# --------------------------------------------------------------------- generate


def test_generate_starts_enrichment_once(app_env, client, alice, monkeypatch):
    uid, headers = alice
    fid = seed_file(app_env.db, uid, questions=())
    started = []
    monkeypatch.setattr(app_env, "run_enrichment_task", lambda file_id, user_id: started.append((file_id, user_id)))

    first = client.post("/api/questions/generate", headers=headers, json={"file_id": fid})
    assert first.status_code == 200 and "skipped" not in first.json()
    assert started == [(fid, uid)]

    again = client.post("/api/questions/generate", headers=headers, json={"file_id": fid})
    assert again.json()["skipped"] is True and "already running" in again.json()["message"]
    assert started == [(fid, uid)]  # not started twice


def test_generate_skips_files_that_already_have_questions(app_env, client, alice, monkeypatch):
    uid, headers = alice
    fid = seed_file(app_env.db, uid, questions=[("Q?", "A.")])
    started = []
    monkeypatch.setattr(app_env, "run_enrichment_task", lambda file_id, user_id: started.append((file_id, user_id)))
    res = client.post("/api/questions/generate", headers=headers, json={"file_id": fid})
    assert res.json()["skipped"] is True and started == []


# ---------------------------------------------------------------------- deletion


def test_delete_file_removes_rows_and_embeddings(app_env, client, alice):
    uid, headers = alice
    fid = seed_file(app_env.db, uid)
    assert client.delete(f"/api/files/{fid}", headers=headers).status_code == 200
    assert FakeIndexer.deleted == [fid]
    assert app_env.db.get_files_for_user(uid) == [] and app_env.db.get_questions_for_file(fid) == []


def test_delete_all_files(app_env, client, alice):
    uid, headers = alice
    ids = [seed_file(app_env.db, uid, name=f"{i}.pdf") for i in range(3)]
    assert client.delete(f"/api/files/all/{uid}", headers=headers).status_code == 200
    assert sorted(FakeIndexer.deleted) == sorted(ids)
    assert app_env.db.get_files_for_user(uid) == []


def test_delete_account_removes_files_embeddings_and_user(app_env, client, alice):
    uid, headers = alice
    fid = seed_file(app_env.db, uid)
    assert client.delete(f"/api/users/{uid}", headers=headers).status_code == 200
    assert FakeIndexer.deleted == [fid]
    assert app_env.db.get_user_by_id(uid) is None and app_env.db.get_questions_for_file(fid) == []
    assert client.get("/api/files", headers=headers).status_code == 401  # token died with the account


def test_email_update_conflict(app_env, client, users):
    a, ha = users.create("alice")
    users.create("bob")
    assert client.put(f"/api/users/{a}/email", headers=ha, json={"new_email": "fresh@example.com"}).status_code == 200
    assert client.put(f"/api/users/{a}/email", headers=ha, json={"new_email": "bob@example.com"}).status_code == 409


# ---------------------------------------------------------------------- interview


def _start(client, headers, **body):
    return client.post("/api/interview/start", headers=headers, json=body)


def test_interview_full_flow(app_env, client, alice):
    uid, headers = alice
    fid = seed_file(app_env.db, uid, questions=[("Q1?", REF), ("Q2?", REF2)])
    started = _start(client, headers, file_id=fid)
    assert started.status_code == 200
    sid = started.json()["session_id"]
    assert started.json()["first_question"] in ("Q1?", "Q2?")

    status = client.get(f"/api/interview/{sid}/status", headers=headers).json()
    assert status["alive"] and status["state"] == "IN_PROGRESS" and status["questions_answered"] == 0

    first = client.post(
        "/api/interview/evaluate", headers=headers, json={"session_id": sid, "user_answer": REF + " " + REF2}
    )
    assert first.status_code == 200
    ev = first.json()
    assert not ev["is_terminal"] and ev["next_question"] in ("Q1?", "Q2?")
    assert 0.0 <= ev["evaluation"]["similarity"] <= 1.0

    last = client.post(
        "/api/interview/evaluate", headers=headers, json={"session_id": sid, "user_answer": "anything at all"}
    ).json()
    assert last["is_terminal"] and last["next_question"] is None

    summary = client.get(f"/api/interview/{sid}/summary", headers=headers).json()
    assert summary["questions_attempted"] == 2 and len(summary["detailed_history"]) == 2
    assert 0 <= summary["average_similarity"] <= 1

    assert client.delete(f"/api/interview/{sid}", headers=headers).status_code == 200
    assert client.get(f"/api/interview/{sid}/status", headers=headers).status_code == 404


def test_interview_is_scoped_to_the_requested_file(app_env, client, alice):
    uid, headers = alice
    f1 = seed_file(app_env.db, uid, "one.pdf", questions=[("F1-A?", REF), ("F1-B?", REF)])
    seed_file(app_env.db, uid, "two.pdf", questions=[("F2-A?", REF2), ("F2-B?", REF2)])
    for _ in range(4):
        started = _start(client, headers, file_id=f1).json()
        seen = {started["first_question"]}
        nxt = client.post(
            "/api/interview/evaluate", headers=headers, json={"session_id": started["session_id"], "user_answer": "x"}
        ).json()
        seen.add(nxt["next_question"])
        assert seen == {"F1-A?", "F1-B?"}


def test_unscoped_interview_uses_all_of_the_users_files(app_env, client, alice):
    uid, headers = alice
    seed_file(app_env.db, uid, "one.pdf", questions=[("F1?", REF)])
    seed_file(app_env.db, uid, "two.pdf", questions=[("F2?", REF2)])
    sid = _start(client, headers).json()["session_id"]
    nxt = client.post("/api/interview/evaluate", headers=headers, json={"session_id": sid, "user_answer": "x"}).json()
    assert nxt["next_question"] in ("F1?", "F2?")


def test_start_without_questions_is_404(app_env, client, alice):
    uid, headers = alice
    empty = seed_file(app_env.db, uid, questions=())
    assert _start(client, headers, file_id=empty).status_code == 404
    assert _start(client, headers).status_code == 404


def test_evaluate_validation(app_env, client, alice):
    uid, headers = alice
    fid = seed_file(app_env.db, uid)
    sid = _start(client, headers, file_id=fid).json()["session_id"]
    too_long = client.post(
        "/api/interview/evaluate", headers=headers, json={"session_id": sid, "user_answer": "x" * 5001}
    )
    assert too_long.status_code == 422
    unknown = client.post("/api/interview/evaluate", headers=headers, json={"session_id": "nope", "user_answer": "x"})
    assert unknown.status_code == 404


def test_evaluating_after_the_last_question_returns_an_error_payload(app_env, client, alice):
    uid, headers = alice
    fid = seed_file(app_env.db, uid, questions=[("Only?", REF)])
    sid = _start(client, headers, file_id=fid).json()["session_id"]
    assert client.post("/api/interview/evaluate", headers=headers, json={"session_id": sid, "user_answer": "a"}).json()[
        "is_terminal"
    ]
    again = client.post("/api/interview/evaluate", headers=headers, json={"session_id": sid, "user_answer": "a"})
    assert again.status_code == 200 and "error" in again.json()


def test_ending_an_unknown_session_is_harmless(client, alice):
    _, headers = alice
    assert client.delete("/api/interview/does-not-exist", headers=headers).status_code == 200


def test_tts_input_limits_are_enforced(client, alice):
    _, headers = alice
    assert client.post("/api/tts", headers=headers, json={"text": "x" * 2001}).status_code == 422
    assert client.post("/api/tts", headers=headers, json={"text": "   "}).status_code == 400

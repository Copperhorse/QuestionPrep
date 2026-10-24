"""Two-user matrix: everything user A owns must be invisible and untouchable for user B."""

import uuid

import pytest
from conftest import FakeIndexer, seed_file

Q_A1 = ("What does photosynthesis convert?", "Light energy into chemical energy stored in glucose.")
Q_A2 = ("What is mitosis?", "Division of one cell into two identical daughter cells.")


@pytest.fixture
def world(app_env, client, users):
    """alice owns a file (with questions) and a live interview session; bob owns nothing of hers."""
    alice, ha = users.create("alice")
    bob, hb = users.create("bob")
    file_id = seed_file(app_env.db, alice, "alice.pdf", questions=[Q_A1, Q_A2])
    started = client.post("/api/interview/start", headers=ha, json={"file_id": file_id})
    assert started.status_code == 200, started.text
    return {
        "alice": alice,
        "ha": ha,
        "bob": bob,
        "hb": hb,
        "file_id": file_id,
        "sid": started.json()["session_id"],
    }


def test_file_listing_is_per_user(client, world):
    assert [f["file_id"] for f in client.get("/api/files", headers=world["ha"]).json()["files"]] == [world["file_id"]]
    assert client.get("/api/files", headers=world["hb"]).json() == {"files": []}


def test_other_users_file_looks_like_a_missing_file(client, world):
    hb, fid = world["hb"], world["file_id"]
    missing = str(uuid.uuid4())

    audit_owned = client.get(f"/api/files/{fid}/audit", headers=hb)
    audit_missing = client.get(f"/api/files/{missing}/audit", headers=hb)
    assert audit_owned.status_code == audit_missing.status_code == 404
    assert audit_owned.json() == audit_missing.json()  # no existence leak

    assert client.post("/api/questions/generate", headers=hb, json={"file_id": fid}).status_code == 404
    assert client.delete(f"/api/files/{fid}", headers=hb).status_code == 404


def test_owner_can_read_audit_but_it_hides_answers(client, world):
    body = client.get(f"/api/files/{world['file_id']}/audit", headers=world["ha"]).json()
    assert body["total_questions"] == 2
    for q in body["questions"]:
        assert "answer_text" not in q and "source_quote" not in q


def test_failed_cross_user_delete_leaves_data_intact(app_env, client, world):
    client.delete(f"/api/files/{world['file_id']}", headers=world["hb"])
    assert len(app_env.db.get_questions_for_file(world["file_id"])) == 2
    assert FakeIndexer.deleted == []


def test_cannot_start_an_interview_on_someone_elses_file(client, world):
    res = client.post("/api/interview/start", headers=world["hb"], json={"file_id": world["file_id"]})
    assert res.status_code == 404


def test_unscoped_interview_never_serves_other_users_questions(client, world):
    res = client.post("/api/interview/start", headers=world["hb"], json={})
    assert res.status_code == 404  # bob has no questions of his own


@pytest.mark.parametrize(
    "method, path, body",
    [
        ("POST", "/api/interview/evaluate", {"session_id": "{sid}", "user_answer": "anything"}),
        ("GET", "/api/interview/{sid}/status", None),
        ("GET", "/api/interview/{sid}/summary", None),
        ("DELETE", "/api/interview/{sid}", None),
    ],
)
def test_other_users_session_is_inaccessible(client, world, method, path, body):
    kwargs = {"json": {k: v.format(sid=world["sid"]) for k, v in body.items()}} if body else {}
    res = client.request(method, path.format(sid=world["sid"]), headers=world["hb"], **kwargs)
    assert res.status_code == 404


def test_cross_user_session_delete_does_not_end_the_session(app_env, client, world):
    client.delete(f"/api/interview/{world['sid']}", headers=world["hb"])
    assert world["sid"] in app_env.active_sessions
    assert client.get(f"/api/interview/{world['sid']}/status", headers=world["ha"]).status_code == 200


@pytest.mark.parametrize(
    "method, path, body",
    [
        ("DELETE", "/api/users/{alice}", None),
        ("PUT", "/api/users/{alice}/email", {"new_email": "evil@example.com"}),
        ("DELETE", "/api/files/all/{alice}", None),
    ],
)
def test_cannot_modify_another_account(app_env, client, world, method, path, body):
    kwargs = {"json": body} if body else {}
    res = client.request(method, path.format(alice=world["alice"]), headers=world["hb"], **kwargs)
    assert res.status_code == 403
    assert app_env.db.get_user_by_id(world["alice"])["email"] == "alice@example.com"
    assert len(app_env.db.get_files_for_user(world["alice"])) == 1


def test_profile_returns_only_the_callers_own_record(client, world):
    assert client.get("/api/auth/profile", headers=world["hb"]).json()["profile"]["username"] == "bob"


def test_a_body_supplied_user_id_is_ignored(client, world):
    """Legacy clients still send user_id; the token must win."""
    res = client.post("/api/interview/start", headers=world["hb"], json={"user_id": world["alice"], "file_id": None})
    assert res.status_code == 404


def test_shared_file_is_visible_to_both_but_not_deleted_from_under_the_other(app_env, client, world):
    app_env.db.assign_file_to_user(world["bob"], world["file_id"])
    assert len(client.get("/api/files", headers=world["hb"]).json()["files"]) == 1
    # alice deleting her account must not remove a file bob still has
    assert client.delete(f"/api/users/{world['alice']}", headers=world["ha"]).status_code == 200
    assert len(app_env.db.get_questions_for_file(world["file_id"])) == 2
    assert [f["file_id"] for f in app_env.db.get_files_for_user(world["bob"])] == [world["file_id"]]

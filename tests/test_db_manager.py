import json
import sqlite3

import pytest
from conftest import seed_file
from qp_core.DBManager import DBManager


def _count(db, table, where="1=1", args=()):
    with db._connection() as con:
        return con.execute(f"SELECT COUNT(*) AS n FROM {table} WHERE {where}", args).fetchone()["n"]


def _chunk_ids(db, file_id):
    return db.get_chunk_ids_for_file(file_id)


# ------------------------------------------------------------------------ users


def test_create_user_and_login(db):
    uid = db.create_user("alice", "alice@example.com", "s3cret-pw")
    assert uid
    assert db.verify_password("alice@example.com", "s3cret-pw") is True
    assert db.verify_password("Alice@Example.com ", "s3cret-pw") is True  # case / whitespace insensitive
    assert db.verify_password("alice@example.com", "wrong") is False
    assert db.verify_password("nobody@example.com", "s3cret-pw") is False
    assert db.verify_password("alice", "s3cret-pw") is False  # the username is not a login


def test_password_is_hashed_with_unique_salt(db):
    a = db.create_user("a", "a@x.com", "same-password")
    b = db.create_user("b", "b@x.com", "same-password")
    with db._connection() as con:
        rows = {r["user_id"]: r["password_hash"] for r in con.execute("SELECT * FROM users")}
    assert "same-password" not in rows[a]
    assert rows[a] != rows[b]  # different salts


def test_duplicate_username_or_email_returns_none(db):
    assert db.create_user("alice", "alice@example.com", "pw")
    assert db.create_user("alice", "other@example.com", "pw") is None
    assert db.create_user("alice2", "alice@example.com", "pw") is None


def test_user_lookups_never_expose_the_hash(db):
    uid = db.create_user("alice", "alice@example.com", "pw")
    for user in (
        db.get_user_by_id(uid),
        db.get_user_by_username("alice"),
        db.get_user_by_email("ALICE@example.com"),
        db.list_users()[0],
    ):
        assert user["username"] == "alice"
        assert "password_hash" not in user
    assert db.get_user_by_id("missing") is None


def test_update_email(db):
    a = db.create_user("a", "a@x.com", "pw")
    db.create_user("b", "b@x.com", "pw")
    assert db.update_user_email(a, "new@x.com") is True
    assert db.get_user_by_id(a)["email"] == "new@x.com"
    assert db.update_user_email(a, "b@x.com") is False  # already taken


def test_delete_user_removes_assignments_and_sessions_but_not_files(db):
    uid = db.create_user("a", "a@x.com", "pw")
    fid = seed_file(db, uid)
    db.save_session_result("s1", uid, "t0", "t1", 1, 0.5, "Medium", "[]")
    assert db.delete_user(uid) is True
    assert db.get_user_by_id(uid) is None
    assert db.get_files_for_user(uid) == []
    assert db.get_session_result("s1") is None
    assert _count(db, "files", "file_id = ?", (fid,)) == 1  # callers delete files explicitly
    assert db.delete_user(uid) is False


# ------------------------------------------------------------------ files / chunks


def test_files_are_scoped_to_users(db):
    a, b = db.create_user("a", "a@x.com", "pw"), db.create_user("b", "b@x.com", "pw")
    fa, fb = seed_file(db, a, "a.pdf"), seed_file(db, b, "b.pdf")
    assert [f["file_id"] for f in db.get_files_for_user(a)] == [fa]
    assert [f["file_id"] for f in db.get_files_for_user(b)] == [fb]
    assert [u["user_id"] for u in db.get_users_for_file(fa)] == [a]


def test_assign_is_idempotent_and_removable(db):
    a = db.create_user("a", "a@x.com", "pw")
    fid = seed_file(db)
    assert db.assign_file_to_user(a, fid) and db.assign_file_to_user(a, fid)
    assert _count(db, "user_files") == 1
    assert db.remove_file_from_user(a, fid) is True
    assert db.get_files_for_user(a) == []


def test_file_metadata_roundtrip_and_simhash_map(db):
    fid = seed_file(db, name="notes.pdf", simhash="ab" * 8)
    assert db.get_all_simhashes() == {"ab" * 8: fid}
    (row,) = db.get_all_files()
    assert (row["file_name"], row["format"], row["content_length"]) == ("notes.pdf", "PDF 1.7", 100)


def test_get_all_simhashes_skips_null(db):
    fid = seed_file(db)
    with db._connection() as con:
        con.execute("UPDATE files SET simhash = NULL WHERE file_id = ?", (fid,))
    assert db.get_all_simhashes() == {}


def test_save_chunks_rejects_empty(db):
    assert db.save_chunks("f", []) is False


def test_chunks_come_back_ordered_and_only_usable_ones(db):
    fid = seed_file(db, questions=())
    extra = [
        {"chunk_id": "c-late", "chunk_index": 5, "content": "late", "evaluation": {"should_use": True}},
        {"chunk_id": "c-skip", "chunk_index": 3, "content": "skip", "evaluation": {"should_use": False}},
    ]
    assert db.save_chunks(fid, extra)
    ordered = [c["chunk_id"] for c in db.get_chunks_for_file_ordered(fid)]
    assert ordered[-1] == "c-late" and "c-skip" not in ordered


# ------------------------------------------------------------------ pending files


def test_pending_file_lifecycle(db):
    fid = seed_file(db, questions=())
    assert db.get_pending_files() == [fid]

    chunk_id = _chunk_ids(db, fid)[0]
    db.save_questions(chunk_id, [{"question_text": "Q?", "answer_text": "A."}])
    assert db.get_pending_files() == []


@pytest.mark.parametrize("how", ["enrichment", "rejection"])
def test_processed_chunks_are_not_pending_again(db, how):
    """Regression for the Phase 1 loop fix: a chunk with no accepted question must not re-appear."""
    fid = seed_file(db, questions=())
    chunk_id = _chunk_ids(db, fid)[0]
    if how == "enrichment":
        db.save_enrichment(chunk_id, {"tags": ["x"], "summary": "s"})
    else:
        db.save_rejections(chunk_id, [{"question": "Q?", "reason": "bad"}])
    assert db.get_pending_files() == []


def test_pending_exclude_and_limit(db):
    ids = [seed_file(db, questions=(), name=f"{i}.pdf") for i in range(3)]
    assert set(db.get_pending_files(limit=10)) == set(ids)
    assert len(db.get_pending_files(limit=2)) == 2
    assert ids[0] not in db.get_pending_files(exclude=[ids[0]])


def test_unusable_chunks_do_not_make_a_file_pending(db):
    fid = seed_file(db, questions=())
    with db._connection() as con:
        con.execute("UPDATE chunks SET should_use = 0 WHERE file_id = ?", (fid,))
    assert db.get_pending_files() == []


# -------------------------------------------------------------- questions / enrich


def test_questions_roundtrip_with_tags(db):
    fid = seed_file(db, questions=(("Q1?", "A1."), ("Q2?", "A2.")))
    chunk_id = _chunk_ids(db, fid)[0]
    db.save_enrichment(chunk_id, {"tags": ["bio", "cells"], "triplets": [], "summary": "s"})

    qs = db.get_questions_for_file(fid)
    assert len(qs) == 2
    assert {q["question_text"] for q in qs} == {"Q1?", "Q2?"}
    assert all(q["tags"] == ["bio", "cells"] for q in qs)
    assert {q["question_id"] for q in qs} == {f"{chunk_id}_q1", f"{chunk_id}_q2"}


def test_questions_for_user_only_include_assigned_files(db):
    a, b = db.create_user("a", "a@x.com", "pw"), db.create_user("b", "b@x.com", "pw")
    seed_file(db, a, questions=(("A's question?", "A."),))
    seed_file(db, b, questions=(("B's question?", "B."),))
    assert [q["question_text"] for q in db.get_questions_for_user(a)] == ["A's question?"]


def test_question_type_is_capitalised_and_defaults_apply(db):
    fid = seed_file(db, questions=())
    chunk_id = _chunk_ids(db, fid)[0]
    db.save_questions(chunk_id, [{"question": " Q? ", "answer": " A. ", "type": "fact"}])
    (q,) = db.get_questions_for_file(fid)
    assert (q["question_text"], q["answer_text"], q["question_type"], q["difficulty"]) == (
        "Q?",
        "A.",
        "Fact",
        "Medium",
    )


def test_invalid_difficulty_is_rejected_by_the_schema(db):
    fid = seed_file(db, questions=())
    with pytest.raises(sqlite3.IntegrityError):
        db.save_questions(
            _chunk_ids(db, fid)[0], [{"question_text": "Q", "answer_text": "A", "difficulty": "Nightmare"}]
        )


def test_rejections_are_stored_and_listed_per_file(db):
    fid = seed_file(db, questions=())
    chunk_id = _chunk_ids(db, fid)[0]
    db.save_rejections(
        chunk_id,
        [
            {"level": "Hard", "question": "Why?", "answer": "Because.", "reason": "no mechanism"},
            {"reason": "Metadata generation failed"},
        ],
    )
    rej = db.get_rejections_for_file(fid)
    assert {r["reason"] for r in rej} == {"no mechanism", "Metadata generation failed"}
    assert {r["rejection_id"] for r in rej} == {f"{chunk_id}_rej1", f"{chunk_id}_rej2"}
    other = seed_file(db, questions=())
    assert db.get_rejections_for_file(other) == []


def test_save_rejections_ignores_empty_list(db):
    db.save_rejections("whatever", [])


# --------------------------------------------------------------------- deletion


def _seed_full(db, user):
    fid = seed_file(db, user)
    chunk_id = _chunk_ids(db, fid)[0]
    db.save_enrichment(chunk_id, {"tags": ["t"]})
    db.save_rejections(chunk_id, [{"reason": "r"}])
    return fid


def test_delete_file_cascades_everywhere(db):
    uid = db.create_user("a", "a@x.com", "pw")
    keep = _seed_full(db, uid)
    gone = _seed_full(db, uid)

    assert db.delete_file(gone) is True
    for table in ("chunks", "files", "user_files"):
        assert _count(db, table, "file_id = ?", (gone,)) == 0
    # chunk-level tables hold nothing for the deleted file's chunks
    with db._connection() as con:
        left = {r["chunk_id"] for r in con.execute("SELECT chunk_id FROM chunks")}
        for table in ("chunk_questions", "chunk_enrichments", "chunk_rejections"):
            owners = {r["chunk_id"] for r in con.execute(f"SELECT chunk_id FROM {table}")}
            assert owners <= left, table
    # ... and the other file is untouched
    assert len(db.get_questions_for_file(keep)) == 1
    assert len(db.get_rejections_for_file(keep)) == 1


def test_delete_missing_file_is_false(db):
    assert db.delete_file("nope") is False


def test_delete_all_files_clears_content_but_keeps_users(db):
    uid = db.create_user("a", "a@x.com", "pw")
    _seed_full(db, uid)
    assert db.delete_all_files() is True
    for table in ("files", "chunks", "chunk_questions", "chunk_enrichments", "chunk_rejections", "user_files"):
        assert _count(db, table) == 0, table
    assert db.get_user_by_id(uid)


# --------------------------------------------------------------- session results


def test_session_result_roundtrip(db):
    uid = db.create_user("a", "a@x.com", "pw")
    history = [{"question_id": "q1", "similarity": 0.8}]
    assert db.save_session_result(
        "s1", uid, "2026-01-01T10:00", "2026-01-01T10:05", 1, 0.8, "Hard", json.dumps(history)
    )
    got = db.get_session_result("s1")
    assert got["history"] == history and "history_json" not in got
    assert (got["questions_attempted"], got["final_difficulty"]) == (1, "Hard")
    assert db.get_session_result("missing") is None


def test_session_results_for_user_newest_first_and_isolated(db):
    a, b = db.create_user("a", "a@x.com", "pw"), db.create_user("b", "b@x.com", "pw")
    db.save_session_result("old", a, "t", "2026-01-01", 1, 0.1, "Easy", "[]")
    db.save_session_result("new", a, "t", "2026-02-01", 1, 0.9, "Hard", "[]")
    db.save_session_result("other", b, "t", "2026-03-01", 1, 0.5, "Medium", "[]")
    assert [r["session_id"] for r in db.get_session_results_for_user(a)] == ["new", "old"]


def test_session_result_is_replaced_on_same_id(db):
    a = db.create_user("a", "a@x.com", "pw")
    db.save_session_result("s", a, "t", "t1", 1, 0.1, "Easy", "[]")
    db.save_session_result("s", a, "t", "t2", 2, 0.9, "Hard", "[]")
    assert db.get_session_result("s")["questions_attempted"] == 2
    assert len(db.get_session_results_for_user(a)) == 1


# ------------------------------------------------------------------- schema / misc


def test_init_is_idempotent_on_an_existing_db(tmp_path):
    path = str(tmp_path / "x.db")
    a = DBManager(path)
    uid = a.create_user("a", "a@x.com", "pw")
    b = DBManager(path)  # re-runs CREATE IF NOT EXISTS + migrations
    assert b.get_user_by_id(uid)


def test_foreign_keys_are_enforced(db):
    with pytest.raises(sqlite3.IntegrityError):
        with db._connection() as con:
            con.execute(
                "INSERT INTO user_files (user_file_id, user_id, file_id, assigned_at) VALUES ('x','nouser','nofile','t')"
            )


# ------------------------------------------------- 2.2: sha256 / per-user duplicates


def test_sha256_lookup_is_scoped_to_the_user(db):
    a, b = db.create_user("a", "a@x.com", "pw"), db.create_user("b", "b@x.com", "pw")
    fid = seed_file(db, a, "a.pdf")
    with db._connection() as con:
        con.execute("UPDATE files SET sha256 = 'abc' WHERE file_id = ?", (fid,))
    assert db.get_file_by_sha256_for_user(a, "abc") == {"file_id": fid, "file_name": "a.pdf"}
    assert db.get_file_by_sha256_for_user(b, "abc") is None
    assert db.get_file_by_sha256_for_user(a, "other") is None


def test_sha256_lookup_ignores_unassigned_files(db):
    a = db.create_user("a", "a@x.com", "pw")
    db.save_file_metadata("f1", "orphan.pdf", "0" * 16, {}, 1, sha256="abc")
    assert db.get_file_by_sha256_for_user(a, "abc") is None


def test_simhashes_are_listed_per_user(db):
    a, b = db.create_user("a", "a@x.com", "pw"), db.create_user("b", "b@x.com", "pw")
    fa = seed_file(db, a, simhash="a" * 16)
    fb = seed_file(db, b, simhash="b" * 16)
    assert db.get_simhashes_for_user(a) == {"a" * 16: fa}
    assert db.get_simhashes_for_user(b) == {"b" * 16: fb}
    assert set(db.get_all_simhashes()) == {"a" * 16, "b" * 16}
    assert db.get_simhashes_for_user("nobody") == {}


def test_get_file_name(db):
    fid = seed_file(db, name="x.pdf")
    assert db.get_file_name(fid) == "x.pdf" and db.get_file_name("missing") is None


def test_existing_database_without_sha256_is_migrated(tmp_path):
    path = str(tmp_path / "old.db")
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE files (file_id TEXT PRIMARY KEY, file_path TEXT, file_name TEXT, simhash TEXT, "
        "format TEXT, title TEXT, author TEXT, creation_date TEXT, processed_at TEXT, content_length INTEGER)"
    )
    con.execute("INSERT INTO files (file_id, file_name, simhash) VALUES ('old', 'old.pdf', 'ff')")
    con.commit()
    con.close()

    migrated = DBManager(path)
    (row,) = migrated.get_all_files()
    assert row["file_id"] == "old" and row["sha256"] is None  # old rows keep working
    assert migrated.save_file_metadata("new", "new.pdf", "0" * 16, {}, 1, sha256="abc")
    DBManager(path)  # second start is a no-op


def test_emails_are_stored_lower_case_and_unique_regardless_of_case(db):
    assert db.create_user("a", "  Mixed@Example.COM ", "pw")
    assert db.get_user_by_username("a")["email"] == "mixed@example.com"
    assert db.create_user("b", "MIXED@example.com", "pw") is None
    assert db.get_user_by_email("nobody@example.com") is None


def test_update_email_normalises_and_checks_case_insensitively(db):
    a, _ = db.create_user("a", "a@x.com", "pw"), db.create_user("b", "b@x.com", "pw")
    assert db.update_user_email(a, "B@X.COM") is False  # taken by b
    assert db.update_user_email(a, "A@X.com") is True  # own address in another case is fine
    assert db.update_user_email(a, " New@X.com ") is True
    assert db.get_user_by_id(a)["email"] == "new@x.com"

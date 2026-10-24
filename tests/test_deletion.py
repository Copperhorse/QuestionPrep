"""Task 2.3: SQLite and Chroma must not drift apart when a delete half-fails."""

import subprocess
import sys
from pathlib import Path

import pytest
from conftest import FakeIndexer, seed_file
from fastapi.testclient import TestClient
from qp_core import reconcile

ROOT = Path(__file__).resolve().parents[1]


def _pending(main):
    return {r["file_id"]: r for r in main.db.list_pending_deletions()}


def _file_exists(main, fid):
    return main.db.get_file_name(fid) is not None


@pytest.fixture
def alice(users):
    return users.create("alice")


# --------------------------------------------------------- single file delete


def test_chroma_is_asked_first_while_the_db_rows_still_exist(app_env, client, alice):
    uid, headers = alice
    fid = seed_file(app_env.db, uid, name="a.pdf")
    assert client.delete(f"/api/files/{fid}", headers=headers).status_code == 200
    assert FakeIndexer.db_state_at_delete[fid] == "a.pdf"  # still in SQLite when Chroma ran
    assert not _file_exists(app_env, fid) and _pending(app_env) == {}


def test_chroma_failure_keeps_the_rows_and_names_the_file(app_env, client, alice):
    uid, headers = alice
    fid = seed_file(app_env.db, uid)
    FakeIndexer.fail_for = {fid}

    res = client.delete(f"/api/files/{fid}", headers=headers)
    assert res.status_code == 502
    assert res.json()["failed"] == [fid] and isinstance(res.json()["detail"], str)

    assert _file_exists(app_env, fid)
    assert len(app_env.db.get_questions_for_file(fid)) == 1  # nothing deleted from SQLite
    assert [f["file_id"] for f in app_env.db.get_files_for_user(uid)] == [fid]
    row = _pending(app_env)[fid]
    assert row["attempts"] == 1 and "chroma unavailable" in row["last_error"]


def test_repeated_failures_count_attempts(app_env, client, alice):
    uid, headers = alice
    fid = seed_file(app_env.db, uid)
    FakeIndexer.fail_for = {fid}
    for _ in range(3):
        assert client.delete(f"/api/files/{fid}", headers=headers).status_code == 502
    assert _pending(app_env)[fid]["attempts"] == 3


def test_next_delete_call_retries_pending_files(app_env, client, alice):
    uid, headers = alice
    stuck = seed_file(app_env.db, uid, name="stuck.pdf")
    other = seed_file(app_env.db, uid, name="other.pdf")
    FakeIndexer.fail_for = {stuck}
    assert client.delete(f"/api/files/{stuck}", headers=headers).status_code == 502

    FakeIndexer.fail_for = set()  # Chroma is back
    assert client.delete(f"/api/files/{other}", headers=headers).status_code == 200

    assert not _file_exists(app_env, stuck) and not _file_exists(app_env, other)
    assert _pending(app_env) == {}
    assert stuck in FakeIndexer.deleted


def test_a_still_failing_retry_stays_pending(app_env, client, alice):
    uid, headers = alice
    stuck = seed_file(app_env.db, uid)
    other = seed_file(app_env.db, uid, name="o.pdf")
    FakeIndexer.fail_for = {stuck}
    client.delete(f"/api/files/{stuck}", headers=headers)
    assert client.delete(f"/api/files/{other}", headers=headers).status_code == 200  # unrelated file is fine
    assert _file_exists(app_env, stuck) and _pending(app_env)[stuck]["attempts"] == 2


def test_startup_retries_pending_deletions(app_env, alice):
    uid, headers = alice
    fid = seed_file(app_env.db, uid)
    FakeIndexer.fail_for = {fid}
    assert app_env._delete_file_everywhere(fid) is not None
    FakeIndexer.fail_for = set()

    with TestClient(app_env.app):  # runs the lifespan (start-up hook)
        pass
    assert not _file_exists(app_env, fid) and _pending(app_env) == {}


def test_retry_survives_chroma_being_down(app_env, alice):
    uid, _ = alice
    fid = seed_file(app_env.db, uid)
    FakeIndexer.fail_for = {fid}
    app_env._delete_file_everywhere(fid)
    FakeIndexer.construct_error = RuntimeError("cannot open chroma")
    assert app_env._retry_pending_deletions() == 0  # no exception
    assert _file_exists(app_env, fid)


def test_chroma_client_failing_to_open_is_handled_like_a_failed_delete(app_env, client, alice):
    uid, headers = alice
    fid = seed_file(app_env.db, uid)
    FakeIndexer.construct_error = RuntimeError("chroma dir locked")
    assert client.delete(f"/api/files/{fid}", headers=headers).status_code == 502
    assert _file_exists(app_env, fid) and fid in _pending(app_env)


def test_a_failed_db_delete_after_chroma_succeeded_is_reported_and_retried(app_env, client, alice, monkeypatch):
    uid, headers = alice
    fid = seed_file(app_env.db, uid)
    monkeypatch.setattr(app_env.db, "delete_file", lambda file_id: False)  # DB write fails
    assert client.delete(f"/api/files/{fid}", headers=headers).status_code == 502
    assert fid in _pending(app_env)


def test_delete_of_someone_elses_file_never_touches_chroma(app_env, client, users):
    a, _ = users.create("alice")
    _, hb = users.create("bob")
    fid = seed_file(app_env.db, a)
    assert client.delete(f"/api/files/{fid}", headers=hb).status_code == 404
    assert FakeIndexer.deleted == [] and FakeIndexer.db_state_at_delete == {}


# ------------------------------------------------------------- bulk / account


def test_delete_all_reports_partial_failure(app_env, client, alice):
    uid, headers = alice
    ids = [seed_file(app_env.db, uid, name=f"{i}.pdf") for i in range(3)]
    FakeIndexer.fail_for = {ids[1]}

    res = client.delete(f"/api/files/all/{uid}", headers=headers)
    assert res.status_code == 207
    body = res.json()
    assert body["failed"] == [ids[1]] and sorted(body["deleted"]) == sorted([ids[0], ids[2]])
    assert [f["file_id"] for f in app_env.db.get_files_for_user(uid)] == [ids[1]]
    assert ids[1] in _pending(app_env)


def test_delete_all_succeeds_when_chroma_is_healthy(app_env, client, alice):
    uid, headers = alice
    seed_file(app_env.db, uid)
    res = client.delete(f"/api/files/all/{uid}", headers=headers)
    assert res.status_code == 200 and res.json()["status"] == "success"


def test_account_is_kept_when_some_embeddings_cannot_be_removed(app_env, client, alice):
    uid, headers = alice
    good, bad = seed_file(app_env.db, uid, name="g.pdf"), seed_file(app_env.db, uid, name="b.pdf")
    FakeIndexer.fail_for = {bad}

    res = client.delete(f"/api/users/{uid}", headers=headers)
    assert res.status_code == 207 and res.json()["failed"] == [bad]
    assert app_env.db.get_user_by_id(uid) is not None  # not deleted, nothing orphaned
    assert client.get("/api/files", headers=headers).status_code == 200  # token still works
    assert not _file_exists(app_env, good) and _file_exists(app_env, bad)

    FakeIndexer.fail_for = set()  # user retries once Chroma is back
    assert client.delete(f"/api/users/{uid}", headers=headers).status_code == 200
    assert app_env.db.get_user_by_id(uid) is None and not _file_exists(app_env, bad)
    assert _pending(app_env) == {}


def test_shared_files_are_left_alone_by_account_deletion(app_env, client, users):
    a, ha = users.create("alice")
    b, _ = users.create("bob")
    fid = seed_file(app_env.db, a)
    app_env.db.assign_file_to_user(b, fid)
    assert client.delete(f"/api/users/{a}", headers=ha).status_code == 200
    assert _file_exists(app_env, fid) and FakeIndexer.deleted == []


# ------------------------------------------------------------------ DB layer


def test_pending_deletion_bookkeeping(db):
    assert db.record_pending_deletion("f1", "boom") == 1
    assert db.record_pending_deletion("f1", "boom again") == 2
    (row,) = db.list_pending_deletions()
    assert (row["file_id"], row["attempts"], row["last_error"]) == ("f1", 2, "boom again")
    db.clear_pending_deletion("f1")
    assert db.list_pending_deletions() == []


def test_deleting_a_file_clears_its_pending_row(db):
    fid = seed_file(db)
    db.record_pending_deletion(fid, "x")
    db.delete_file(fid)
    assert db.list_pending_deletions() == []


# ----------------------------------------------------- real Chroma (temp dir)


def _real_indexer(tmp_path, db_path=None):
    from qp_pipeline.Embedder import VectorIndexer

    return VectorIndexer(persist_directory=str(tmp_path / "chroma"), db_path=str(db_path or tmp_path / "x.db"))


def _add(indexer, qid, file_id):
    indexer._store.add_qa_pair(qid, "Q?", "A.", [0.1, 0.2, 0.3], {"file_id": file_id})


def test_real_chroma_delete_removes_only_that_files_embeddings(tmp_path):
    ix = _real_indexer(tmp_path)
    _add(ix, "q1", "file-a")
    _add(ix, "q2", "file-a")
    _add(ix, "q3", "file-b")
    assert ix.delete_embeddings_for_file("file-a") == 2
    assert ix._store.count() == 1
    assert ix.delete_embeddings_for_file("file-a") == 0  # idempotent


def test_real_chroma_delete_raises_so_callers_can_keep_the_rows(tmp_path, monkeypatch):
    ix = _real_indexer(tmp_path)
    _add(ix, "q1", "file-a")
    monkeypatch.setattr(ix._store._collection, "get", lambda **k: (_ for _ in ()).throw(RuntimeError("down")))
    with pytest.raises(RuntimeError):
        ix.delete_embeddings_for_file("file-a")


# ----------------------------------------------------------------- reconcile


@pytest.fixture
def drift(tmp_path, db):
    """SQLite: keep (2 questions, indexed), nodocs (question, not indexed), empty (no questions).
    Chroma: embeddings for keep, plus orphans for a deleted file and one with no file_id."""
    keep = seed_file(db, questions=[("Q1?", "A."), ("Q2?", "A.")], name="keep.pdf")
    nodocs = seed_file(db, name="nodocs.pdf")
    seed_file(db, questions=(), name="empty.pdf")
    ix = _real_indexer(tmp_path)
    _add(ix, "keep-1", keep)
    _add(ix, "keep-2", keep)
    _add(ix, "ghost-1", "deleted-file-id")
    _add(ix, "ghost-2", "deleted-file-id")
    ix._store._collection.upsert(ids=["nometa"], embeddings=[[0.3, 0.2, 0.1]], metadatas=[{"x": 1}], documents=["d"])
    return {"ix": ix, "db": db, "keep": keep, "nodocs": nodocs, "chroma_dir": str(tmp_path / "chroma")}


def test_reconcile_finds_orphans_and_unindexed_files(drift):
    report = reconcile.compare(drift["ix"]._store._collection, drift["db"].db_path)
    assert report.chroma_total == 5
    assert sorted(report.orphan_ids) == ["ghost-1", "ghost-2", "nometa"]
    assert report.orphan_file_ids == {"deleted-file-id", ""}
    assert report.unindexed_file_ids == [drift["nodocs"]]  # 'empty' has no questions -> not expected in Chroma
    assert not report.clean


def test_reconcile_fix_deletes_only_orphans(drift):
    coll = drift["ix"]._store._collection
    report = reconcile.compare(coll, drift["db"].db_path)
    assert reconcile.delete_orphans(coll, report) == 3
    after = reconcile.compare(coll, drift["db"].db_path)
    assert after.orphan_ids == [] and after.chroma_total == 2  # keep-1, keep-2 untouched


def test_reconcile_reports_pending_deletions(drift):
    drift["db"].record_pending_deletion("stuck", "x")
    report = reconcile.compare(drift["ix"]._store._collection, drift["db"].db_path)
    assert report.pending_deletions == ["stuck"]


def test_reconcile_paginates(tmp_path, db, monkeypatch):
    monkeypatch.setattr(reconcile, "_PAGE", 2)
    ix = _real_indexer(tmp_path)
    for i in range(5):
        _add(ix, f"g{i}", "gone")
    report = reconcile.compare(ix._store._collection, db.db_path)
    assert len(report.orphan_ids) == 5


def test_reconcile_clean_state(tmp_path, db):
    fid = seed_file(db)
    ix = _real_indexer(tmp_path)
    _add(ix, "q", fid)
    assert reconcile.compare(ix._store._collection, db.db_path).clean


def _run_script(drift, *extra):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "reconcile_chroma.py"),
            "--db",
            drift["db"].db_path,
            "--chroma-dir",
            drift["chroma_dir"],
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env={"ANONYMIZED_TELEMETRY": "False", "PATH": "/usr/bin:/bin"},
    )


def test_script_reports_then_fixes(drift):
    first = _run_script(drift)
    assert first.returncode == 1
    assert "Orphan embeddings (file not in SQLite): 3" in first.stdout
    assert "deleted-file-id" in first.stdout and drift["nodocs"] in first.stdout

    fixed = _run_script(drift, "--fix")
    assert "Deleted 3 orphan embedding(s)" in fixed.stdout
    again = _run_script(drift)
    assert "Orphan embeddings (file not in SQLite): 0" in again.stdout
    assert again.returncode == 1  # the unindexed file is still reported


def test_script_exits_2_when_the_db_is_missing(tmp_path):
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "reconcile_chroma.py"), "--db", str(tmp_path / "nope.db")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 2 and "not found" in r.stderr


# --------------------------------------------- D4: QP_INDEX_EMBEDDINGS flag


class _Enricher:
    def enrich_single_file(self, file_id):
        pass


class _Indexer:
    indexed: list = []

    def index_file(self, file_id):
        _Indexer.indexed.append(file_id)


@pytest.mark.parametrize("flag, expected", [(True, ["f1"]), (False, [])])
def test_embedding_indexing_can_be_switched_off(app_env, monkeypatch, flag, expected):
    _Indexer.indexed = []
    monkeypatch.setattr(app_env, "_ensure_llama_running", lambda: True)
    monkeypatch.setattr(app_env, "EnrichmentManager", _Enricher)
    monkeypatch.setattr(app_env, "VectorIndexer", _Indexer)
    monkeypatch.setattr(app_env, "INDEX_EMBEDDINGS", flag)
    app_env.run_enrichment_task("f1", "user-1")
    assert _Indexer.indexed == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        ("0", False),
        ("false", False),
        ("OFF", False),
        (" no ", False),
        ("1", True),
        ("yes", True),
        ("", True),
        (None, True),
    ],
)
def test_index_flag_parsing(app_env, monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("QP_INDEX_EMBEDDINGS", raising=False)
    else:
        monkeypatch.setenv("QP_INDEX_EMBEDDINGS", value)
    assert app_env._env_flag("QP_INDEX_EMBEDDINGS") is expected

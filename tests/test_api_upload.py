"""Upload validation and duplicate handling (task 2.2). Docling is replaced by a stub that
returns the text following the PDF header, so the real chunker / evaluator / SimHash run."""

import io
import re

import pytest

UPLOAD_TMP = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}_")

BIO = (
    "# Biology\n\n## Cells\n\nMitosis is the process by which a eukaryotic cell divides into two "
    "genetically identical daughter cells. It proceeds through prophase, metaphase, anaphase and "
    "telophase, followed by cytokinesis, which splits the cytoplasm between the two new cells.\n"
)
HISTORY = (
    "# History\n\n## Revolution\n\nThe French Revolution began in 1789 with the storming of the "
    "Bastille, driven by fiscal crisis and Enlightenment ideals. It abolished the monarchy and led "
    "to the rise of Napoleon Bonaparte, reshaping the political landscape of Europe.\n"
)


def pdf(text: str) -> bytes:
    return b"%PDF-1.7\n" + text.encode()


class StubConverter:
    def process_document(self, path):
        raw = open(path, "rb").read()
        return {"format": "PDF 1.7", "title": ""}, raw.split(b"\n", 1)[1].decode()


@pytest.fixture
def upload(app_env, client, monkeypatch):
    """upload(headers, body, name) -> response. Also captures SSE-style emit() lines."""
    monkeypatch.setattr(app_env.models, "get_docling_converter", lambda: StubConverter())
    lines, scopes = [], []

    def fake_emit(message, user_id=None):
        lines.append(message)
        scopes.append(user_id)

    monkeypatch.setattr(app_env, "emit", fake_emit)

    def _upload(headers, body: bytes, name="notes.pdf"):
        return client.post(
            "/api/files/ingest", headers=headers, files={"file": (name, io.BytesIO(body), "application/pdf")}
        )

    _upload.lines = lines
    _upload.scopes = scopes
    return _upload


def _leftover_uploads(app_env):
    """Temp files from uploads (named <uuid>_<filename>) that were not cleaned up."""
    return [p.name for p in app_env.DATA_DIR.iterdir() if UPLOAD_TMP.match(p.name)]


def _names(db, user_id):
    return sorted(f["file_name"] for f in db.get_files_for_user(user_id))


# ------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "body",
    [b"just some text", b"", b"PK\x03\x04 zip", b"%PDF", b" %PDF-1.7", b"<html>%PDF-1.7</html>"],
    ids=["text", "empty", "zip", "truncated-magic", "leading-space", "magic-not-at-start"],
)
def test_non_pdf_is_rejected_with_400(app_env, users, upload, body):
    uid, headers = users.create("alice")
    res = upload(headers, body, name="totally-a.pdf")  # a .pdf name and PDF content-type prove nothing
    assert res.status_code == 400
    assert app_env.db.get_files_for_user(uid) == [] and _leftover_uploads(app_env) == []


def test_oversize_upload_is_rejected_with_413_while_streaming(app_env, users, upload, monkeypatch):
    uid, headers = users.create("alice")
    monkeypatch.setattr(app_env, "MAX_UPLOAD_BYTES", 2000)
    res = upload(headers, pdf("x" * 5000))  # under the Content-Length pre-check slack, over the limit
    assert res.status_code == 413
    assert app_env.db.get_files_for_user(uid) == [] and _leftover_uploads(app_env) == []


def test_oversize_upload_is_rejected_before_the_body_is_read(app_env, users, upload, monkeypatch):
    _, headers = users.create("alice")
    monkeypatch.setattr(app_env, "MAX_UPLOAD_BYTES", 2000)
    res = upload(headers, pdf("x" * (2 * 1024 * 1024)))  # declared size > limit + 1 MiB envelope
    assert res.status_code == 413 and "too large" in res.json()["detail"]
    assert _leftover_uploads(app_env) == []


def test_upload_exactly_at_the_limit_is_accepted(app_env, users, upload, monkeypatch):
    uid, headers = users.create("alice")
    body = pdf(BIO)
    monkeypatch.setattr(app_env, "MAX_UPLOAD_BYTES", len(body))
    assert upload(headers, body).status_code == 200
    assert _names(app_env.db, uid) == ["notes.pdf"]


def test_default_limit_is_50_mb(app_env):
    assert app_env.MAX_UPLOAD_BYTES == 50 * 1024 * 1024


def test_valid_upload_is_ingested_and_temp_file_removed(app_env, users, upload):
    uid, headers = users.create("alice")
    res = upload(headers, pdf(BIO))
    assert res.status_code == 200 and res.json()["status"] == "processing"
    (row,) = app_env.db.get_files_for_user(uid)
    assert row["file_name"] == "notes.pdf" and len(row["sha256"]) == 64
    assert any("ingested" in line for line in upload.lines)
    assert set(upload.scopes) == {uid}  # every ingest line is addressed to the uploader only
    assert _leftover_uploads(app_env) == []


# ------------------------------------------------------------ exact duplicates


def test_same_bytes_twice_gives_409_and_one_row(app_env, users, upload):
    uid, headers = users.create("alice")
    assert upload(headers, pdf(BIO), "first.pdf").status_code == 200
    (first,) = app_env.db.get_files_for_user(uid)

    again = upload(headers, pdf(BIO), "renamed.pdf")  # a different filename doesn't matter
    assert again.status_code == 409
    body = again.json()
    assert body["file_id"] == first["file_id"] and body["file_name"] == "first.pdf"
    assert "first.pdf" in body["detail"] and isinstance(body["detail"], str)  # the UI shows `detail`
    assert len(app_env.db.get_files_for_user(uid)) == 1
    assert len(app_env.db.get_all_files()) == 1
    assert _leftover_uploads(app_env) == []


def test_another_user_uploading_the_same_bytes_is_unaffected(app_env, users, upload):
    a, ha = users.create("alice")
    b, hb = users.create("bob")
    assert upload(ha, pdf(BIO)).status_code == 200
    assert upload(hb, pdf(BIO)).status_code == 200  # no 409 and no "duplicate" skip for bob
    (fa,), (fb,) = app_env.db.get_files_for_user(a), app_env.db.get_files_for_user(b)
    assert fa["file_id"] != fb["file_id"]  # per-user (D1): each account has its own copy
    assert len(app_env.db.get_all_files()) == 2
    assert not any("near-duplicate" in line for line in upload.lines)


def test_reupload_is_allowed_after_deleting_the_file(app_env, users, client, upload):
    uid, headers = users.create("alice")
    upload(headers, pdf(BIO))
    (row,) = app_env.db.get_files_for_user(uid)
    assert client.delete(f"/api/files/{row['file_id']}", headers=headers).status_code == 200
    assert upload(headers, pdf(BIO)).status_code == 200
    assert len(app_env.db.get_files_for_user(uid)) == 1


def test_a_second_upload_while_the_first_is_processing_is_409(app_env, users, upload, monkeypatch):
    _, headers = users.create("alice")
    monkeypatch.setattr(app_env, "run_ingestion_task", lambda *a, **k: None)  # never finishes
    assert upload(headers, pdf(BIO)).status_code == 200
    res = upload(headers, pdf(BIO))
    assert res.status_code == 409 and "already being processed" in res.json()["detail"]


def test_the_in_flight_marker_is_cleared_even_when_ingestion_fails(app_env, users, upload, monkeypatch):
    class Boom:
        def process_document(self, path):
            raise RuntimeError("docling exploded")

    monkeypatch.setattr(app_env.models, "get_docling_converter", lambda: Boom())
    uid, headers = users.create("alice")
    assert upload(headers, pdf(BIO)).status_code == 200
    assert app_env._ingesting == set()
    assert any("failed" in line and "docling exploded" in line for line in upload.lines)
    assert app_env.db.get_files_for_user(uid) == []


# ----------------------------------------------------------- near duplicates


def test_near_duplicate_is_skipped_and_reported(app_env, users, upload):
    uid, headers = users.create("alice")
    upload(headers, pdf(BIO), "bio.pdf")
    res = upload(headers, pdf(BIO + " See also."), "bio-v2.pdf")
    assert res.status_code == 200  # only knowable after conversion, so it's reported via the status feed
    assert _names(app_env.db, uid) == ["bio.pdf"]
    msg = next(line for line in upload.lines if "near-duplicate" in line)
    assert "bio.pdf" in msg and "bio-v2.pdf" in msg and msg.startswith("[WARNING]")
    assert not any("ingested" in line for line in upload.lines[-2:])
    assert _leftover_uploads(app_env) == []


def test_unrelated_documents_are_both_kept(app_env, users, upload):
    uid, headers = users.create("alice")
    upload(headers, pdf(BIO), "bio.pdf")
    upload(headers, pdf(HISTORY), "history.pdf")
    assert _names(app_env.db, uid) == ["bio.pdf", "history.pdf"]


def test_near_duplicates_are_judged_per_user(app_env, users, upload):
    a, ha = users.create("alice")
    b, hb = users.create("bob")
    upload(ha, pdf(BIO), "bio.pdf")
    upload(hb, pdf(BIO + " See also."), "bio-v2.pdf")
    assert _names(app_env.db, b) == ["bio-v2.pdf"]  # alice's file is invisible to bob's check
    assert not any("near-duplicate" in line for line in upload.lines)

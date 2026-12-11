import pytest
from qp_core.IDGenerator import IDGenerator
from qp_core.SimHashHandler import SimHashHandler
from qp_pipeline.ChunkEvaluator import ChunkEvaluator
from qp_pipeline.ingester import ingest
from qp_pipeline.MarkdownChunker import ChunkConfig, MarkdownChunker

MARKDOWN = (
    "# Biology\n\n## Cells\n\n"
    "Mitosis is the process by which a eukaryotic cell divides into two genetically identical "
    "daughter cells. It proceeds through prophase, metaphase, anaphase and telophase, followed "
    "by cytokinesis, which splits the cytoplasm between the two new cells.\n"
)


class StubConverter:
    def __init__(self, markdown=MARKDOWN, error=None):
        self.markdown, self.error = markdown, error

    def process_document(self, path):
        if self.error:
            raise self.error
        return {"format": "PDF 1.7", "title": "Bio"}, self.markdown


def run(db, converter, path="/tmp/1234_notes.pdf", simhash=None, **kw):
    return ingest(
        path,
        db,
        converter,
        MarkdownChunker(ChunkConfig(max_chunk_tokens=1000)),
        ChunkEvaluator(),
        IDGenerator(),
        simhash or SimHashHandler(),
        **kw,
    )


def test_successful_ingest_saves_file_chunks_and_simhash(db):
    result = run(db, StubConverter())
    assert result.status == "ok" and result.ok
    file_id = result.file_id
    (row,) = db.get_all_files()
    assert row["file_id"] == file_id
    assert row["file_name"] == "notes.pdf"  # the "<uuid>_" upload prefix is stripped
    assert (row["title"], row["format"]) == ("Bio", "PDF 1.7")
    assert row["simhash"] and len(row["simhash"]) == 16
    assert db.get_chunks_for_file_ordered(file_id)
    assert db.get_pending_files() == [file_id]


def test_ingest_registers_the_simhash_for_later_duplicate_checks(db):
    sh = SimHashHandler()
    run(db, StubConverter(), simhash=sh)
    assert sh.check_duplicate(MARKDOWN)["is_duplicate"] is True


@pytest.mark.parametrize("markdown", ["", None])
def test_empty_conversion_fails_cleanly(db, markdown):
    result = run(db, StubConverter(markdown=markdown))
    assert result.status == "failed" and result.file_id is None and result.message
    assert db.get_all_files() == []


def test_converter_exception_fails_cleanly(db):
    result = run(db, StubConverter(error=RuntimeError("boom")))
    assert result.status == "failed" and "boom" in result.message
    assert db.get_all_files() == []


def test_near_duplicate_is_skipped_and_reports_the_original(db):
    sh = SimHashHandler()
    first = run(db, StubConverter(), simhash=sh)
    second = run(db, StubConverter(), simhash=sh, on_duplicate="skip")
    assert second.status == "duplicate" and second.duplicate_of == first.file_id
    assert second.file_id is None and not second.ok
    assert len(db.get_all_files()) == 1  # nothing saved for the duplicate


def test_duplicate_can_be_declined_interactively(db, monkeypatch):
    sh = SimHashHandler()
    first = run(db, StubConverter(), simhash=sh)
    monkeypatch.setattr("builtins.input", lambda *_: "n")
    result = run(db, StubConverter(), simhash=sh)
    assert (result.status, result.duplicate_of) == ("duplicate", first.file_id)
    assert len(db.get_all_files()) == 1


def test_duplicate_can_be_confirmed_interactively(db, monkeypatch):
    sh = SimHashHandler()
    run(db, StubConverter(), simhash=sh)
    monkeypatch.setattr("builtins.input", lambda *_: "y")
    result = run(db, StubConverter(), simhash=sh)
    assert result.ok and len(db.get_all_files()) == 2


def test_sha256_is_stored_with_the_file(db):
    result = run(db, StubConverter(), sha256="ab" * 32)
    (row,) = db.get_all_files()
    assert row["file_id"] == result.file_id and row["sha256"] == "ab" * 32

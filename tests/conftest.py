"""
Shared fixtures. Nothing here needs a GPU, network or llama server.

The orchestrator reads QP_DATA_DIR / QP_JWT_SECRET at import time, so both are set
before `main` is imported (a throwaway data dir keeps the real DB and .jwt_secret
untouched).
"""

import atexit
import os
import shutil
import tempfile
import zlib

_TEST_DATA_DIR = tempfile.mkdtemp(prefix="qp-test-data-")
atexit.register(shutil.rmtree, _TEST_DATA_DIR, ignore_errors=True)
os.environ["QP_NO_DOTENV"] = "1"  # never load a developer's real .env (it may hold an API key) in tests
os.environ["QP_DATA_DIR"] = _TEST_DATA_DIR
os.environ["QP_JWT_SECRET"] = "test-secret-not-for-production"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # chromadb: no network calls from tests

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from qp_core.auth import create_token  # noqa: E402
from qp_core.DBManager import DBManager  # noqa: E402

# --------------------------------------------------------------------------- fakes


class FakeBiEncoder:
    """Deterministic stand-in for SentenceTransformer.

    `vectors` maps exact text -> vector. Unknown text falls back to a hashed
    bag-of-words vector, so similar strings are close and unrelated ones are not.
    """

    def __init__(self, vectors=None, dim=64):
        self.vectors = vectors or {}
        self.dim = dim
        self.calls = 0

    def _embed(self, text):
        if text in self.vectors:
            return np.asarray(self.vectors[text], dtype=np.float32)
        v = np.zeros(self.dim, dtype=np.float32)
        for word in text.lower().split():
            v[zlib.crc32(word.encode()) % self.dim] += 1.0
        return v

    def encode(self, texts, convert_to_tensor=False, **_):
        self.calls += 1
        arr = np.stack([self._embed(t) for t in texts])
        return torch.tensor(arr) if convert_to_tensor else arr


class FakeCrossEncoder:
    """Stand-in for CrossEncoder(nli-deberta). Logit order: [contradiction, entailment, neutral].

    `logits` is either one triple (used for every pair) or a callable
    (premise, hypothesis) -> triple.
    """

    def __init__(self, logits=(0.0, 4.0, 0.0)):
        self.logits = logits
        self.calls = []

    def predict(self, pairs, **_):
        self.calls.append([tuple(p) for p in pairs])
        rows = [
            self.logits(p[0], p[1]) if callable(self.logits) else self.logits
            for p in pairs
        ]
        return np.asarray(rows, dtype=np.float32)


@pytest.fixture
def fake_models(monkeypatch):
    """Patch LogicEngine's model loaders. Returns (bi, ce) so tests can tune them."""
    from qp_pipeline.game_loop import LogicEngine

    bi, ce = FakeBiEncoder(), FakeCrossEncoder()
    monkeypatch.setattr(LogicEngine, "_get_bi_encoder", classmethod(lambda cls: bi))
    monkeypatch.setattr(LogicEngine, "_get_ce_model", classmethod(lambda cls: ce))
    return bi, ce


# ------------------------------------------------------------------------ database


@pytest.fixture
def db(tmp_path) -> DBManager:
    return DBManager(db_path=str(tmp_path / "test.db"))


def seed_file(
    db: DBManager,
    user_id: str | None = None,
    name: str = "notes.pdf",
    questions=(("What is mitosis?", "Cell division into two identical cells."),),
    simhash: str = "0" * 16,
) -> str:
    """Insert one file with one chunk and the given (question, answer[, difficulty]) tuples."""
    import uuid

    file_id = str(uuid.uuid4())
    chunk_id = str(uuid.uuid4())
    assert db.save_file_metadata(file_id, name, simhash, {"format": "PDF 1.7"}, 100)
    assert db.save_chunks(
        file_id,
        [
            {
                "chunk_id": chunk_id,
                "chunk_index": 0,
                "content": "Mitosis is cell division. " * 10,
                "estimated_tokens": 60,
                "metadata": {"content_type": "prose", "section_header": "Cells"},
                "evaluation": {"quality_score": 80.0, "should_use": True},
            }
        ],
    )
    if questions:
        db.save_questions(
            chunk_id,
            [
                {
                    "question_text": q[0],
                    "answer_text": q[1],
                    "question_type": "Fact",
                    "difficulty": q[2] if len(q) > 2 else "Medium",
                    "source_quote": "Mitosis is cell division.",
                }
                for q in questions
            ],
        )
    if user_id:
        db.assign_file_to_user(user_id, file_id)
    return file_id


# ---------------------------------------------------------------------------- API


class FakeIndexer:
    """Replaces qp_pipeline.Embedder.VectorIndexer inside main.

    fail_for: file ids whose delete raises. construct_error: makes VectorIndexer() itself raise.
    db_state_at_delete: {file_id: file_name-or-None} as seen in SQLite at the moment Chroma was asked
    to delete, to prove Chroma is touched before SQLite.
    """

    deleted: list[str] = []
    fail_for: set[str] = set()
    construct_error: Exception | None = None
    db_state_at_delete: dict = {}
    main = None  # set by app_env

    def __init__(self, *a, **k):
        if FakeIndexer.construct_error:
            raise FakeIndexer.construct_error

    def delete_embeddings_for_file(self, file_id):
        if FakeIndexer.main is not None:
            FakeIndexer.db_state_at_delete[file_id] = FakeIndexer.main.db.get_file_name(file_id)
        if file_id in FakeIndexer.fail_for:
            raise RuntimeError("chroma unavailable")
        FakeIndexer.deleted.append(file_id)

    def index_file(self, file_id):  # pragma: no cover - not used by API tests
        return 0


@pytest.fixture(scope="session")
def main_mod():
    import apps.orchestrator.main as main

    return main


@pytest.fixture
def app_env(main_mod, tmp_path, monkeypatch, fake_models):
    """The orchestrator wired to a fresh temp DB, fake models and a fake Chroma."""
    main = main_mod
    db = DBManager(db_path=str(tmp_path / "api.db"))
    monkeypatch.setattr(main, "db", db)
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "api.db")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(main, "DATA_DIR", data_dir)  # upload temp files land here
    monkeypatch.setattr(main, "VectorIndexer", FakeIndexer)
    # Never ask a real llama server on :8080 (a developer's running app would make /api/status report True).
    monkeypatch.setattr(main, "_llama_is_healthy", lambda: False)
    FakeIndexer.deleted = []
    FakeIndexer.fail_for = set()
    FakeIndexer.construct_error = None
    FakeIndexer.db_state_at_delete = {}
    FakeIndexer.main = main
    for state in (
        main.active_sessions,
        main._session_last_active,
        main._session_locks,
        main._enriching_files,
        main._ingesting,
    ):
        state.clear()
    monkeypatch.setattr(main.limiter, "enabled", False)
    return main


@pytest.fixture
def client(app_env):
    return TestClient(app_env.app)


class Users:
    """Creates accounts straight in the DB and hands back ready-to-use auth headers."""

    def __init__(self, main):
        self.main = main

    def create(self, name: str):
        user_id = self.main.db.create_user(name, f"{name}@example.com", "pw-" + name)
        assert user_id, "user creation failed"
        token = create_token(user_id, self.main.JWT_SECRET)
        return user_id, {"Authorization": f"Bearer {token}"}


@pytest.fixture
def users(app_env):
    return Users(app_env)

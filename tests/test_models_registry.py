"""Task 2.5: each heavy model is constructed once per process, however many components ask."""

import threading
import time

import pytest
import sentence_transformers
from qp_core import models


class Counting:
    """Stand-in for SentenceTransformer / CrossEncoder that records every construction."""

    instances: list = []
    fail_local = False  # raise when local_files_only=True (cache miss)
    fail_always = False
    delay = 0.0

    def __init__(self, name, device="cpu", local_files_only=False):
        if self.delay:
            time.sleep(self.delay)
        if type(self).fail_always or (local_files_only and type(self).fail_local):
            raise OSError("not available")
        self.name, self.device, self.local_only = name, device, local_files_only
        type(self).instances.append(self)

    def encode(self, texts, **kw):
        return [[0.0]] * (len(texts) if isinstance(texts, list) else 1)

    def predict(self, pairs, **kw):
        return [[0.0, 1.0, 0.0]] * len(pairs)


def _make(kind):
    return type(kind, (Counting,), {"instances": [], "fail_local": False, "fail_always": False, "delay": 0.0})


@pytest.fixture
def fake_st(monkeypatch):
    """Counting SentenceTransformer + CrossEncoder, fresh registry, before/after."""
    bi, ce = _make("FakeSentenceTransformer"), _make("FakeCrossEncoder")
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", bi)
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", ce)
    models._reset_for_tests()
    yield bi, ce
    models._reset_for_tests()


# ---------------------------------------------------------------- the registry


def test_models_are_cached(fake_st):
    bi, ce = fake_st
    assert models.get_bi_encoder() is models.get_bi_encoder()
    assert models.get_cross_encoder() is models.get_cross_encoder()
    assert len(bi.instances) == 1 and len(ce.instances) == 1


def test_different_names_are_separate_entries(fake_st):
    bi, _ = fake_st
    models.get_bi_encoder("model-a")
    models.get_bi_encoder("model-b")
    models.get_bi_encoder("model-a")
    assert sorted(m.name for m in bi.instances) == ["model-a", "model-b"]


def test_concurrent_first_calls_load_once(fake_st):
    bi, _ = fake_st
    bi.delay = 0.2
    got = []
    threads = [threading.Thread(target=lambda: got.append(models.get_bi_encoder())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(bi.instances) == 1
    assert len({id(m) for m in got}) == 1 and len(got) == 8


def test_local_files_are_tried_first_then_download(fake_st):
    bi, _ = fake_st
    bi.fail_local = True  # cache miss
    model = models.get_bi_encoder()
    assert [m.local_only for m in bi.instances] == [False]  # only the download succeeded
    assert model.name == models.BI_ENCODER_NAME
    models.get_bi_encoder()
    assert len(bi.instances) == 1  # and it's cached from then on


def test_warm_cache_never_downloads(fake_st):
    bi, _ = fake_st
    models.get_bi_encoder()
    assert [m.local_only for m in bi.instances] == [True]


def test_a_failed_load_is_not_cached(fake_st):
    bi, _ = fake_st
    bi.fail_always = True
    with pytest.raises(OSError):
        models.get_bi_encoder()
    bi.fail_always = False
    assert models.get_bi_encoder().name == models.BI_ENCODER_NAME  # retried and now works


def test_device_comes_from_get_device(fake_st, monkeypatch):
    monkeypatch.setattr(models, "get_device", lambda: "cuda:1")
    assert models.get_bi_encoder().device == "cuda:1"
    assert models.get_cross_encoder().device == "cuda:1"


def test_loaded_models_and_counts(fake_st):
    models.get_bi_encoder()
    models.get_bi_encoder()
    models.get_cross_encoder()
    listing = models.loaded_models()
    assert {(m["kind"], m["name"]) for m in listing} == {
        ("bi-encoder", models.BI_ENCODER_NAME),
        ("cross-encoder", models.CROSS_ENCODER_NAME),
    }
    assert models.load_count("bi-encoder") == 1 and models.load_count("cross-encoder", models.CROSS_ENCODER_NAME) == 1


def test_shared_model_serialises_inference_and_delegates(fake_st):
    active, peak = [0], [0]

    class Slow:
        marker = "delegated"

        def encode(self, texts, **kw):
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            time.sleep(0.05)
            active[0] -= 1
            return texts

    shared = models.SharedModel(Slow())
    threads = [threading.Thread(target=shared.encode, args=(["x"],)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 1
    assert shared.marker == "delegated"


# ------------------------------------- every component uses the shared instances


def test_enricher_game_loop_and_embedder_share_one_instance_of_each_model(fake_st, tmp_path, monkeypatch):
    from qp_pipeline import Embedder, Enricher
    from qp_pipeline.game_loop import ChromaVerifier, LogicEngine

    bi, ce = fake_st
    monkeypatch.setattr(Enricher, "DB_PATH", str(tmp_path / "e.db"))

    first = Enricher.EnrichmentManager()  # one "Generate" click
    second = Enricher.EnrichmentManager()  # another click
    indexer = Embedder.VectorIndexer(persist_directory=str(tmp_path / "chroma"), db_path=str(tmp_path / "e.db"))
    verifier = ChromaVerifier(persist_directory=str(tmp_path / "none"))

    seen_bi = {
        id(first.validator.bi_encoder),
        id(second.validator.bi_encoder),
        id(LogicEngine._get_bi_encoder()),
        id(indexer._get_model()),
        id(verifier._get_model()),
    }
    seen_ce = {id(first.validator.cross_encoder), id(second.validator.cross_encoder), id(LogicEngine._get_ce_model())}

    assert len(seen_bi) == 1 and len(seen_ce) == 1
    assert len(bi.instances) == 1 and len(ce.instances) == 1  # constructed exactly once in total


def test_two_generate_runs_do_not_reload(fake_st, tmp_path, monkeypatch):
    from qp_pipeline import Enricher

    bi, ce = fake_st
    monkeypatch.setattr(Enricher, "DB_PATH", str(tmp_path / "e.db"))
    managers = [Enricher.EnrichmentManager() for _ in range(3)]
    assert len(bi.instances) == 0 and len(ce.instances) == 0  # a prose-only run loads no model up front
    for m in managers:
        m.validator  # what the first math chunk does
    assert len(bi.instances) == 1 and len(ce.instances) == 1


# ---------------------------- game_loop keeps its "cross-encoder is optional" behaviour


@pytest.fixture
def engine_cls(monkeypatch):
    from qp_pipeline.game_loop import LogicEngine

    monkeypatch.setattr(LogicEngine, "_ce_skipped", False)
    return LogicEngine


def test_cross_encoder_failure_degrades_and_is_not_retried(fake_st, engine_cls):
    _, ce = fake_st
    ce.fail_always = True
    assert engine_cls._get_ce_model() is None and engine_cls._ce_skipped is True
    ce.fail_always = False
    assert engine_cls._get_ce_model() is None  # stays skipped for the life of the process
    assert ce.instances == []


def test_bi_encoder_failure_returns_none_and_is_retried(fake_st, engine_cls):
    bi, _ = fake_st
    bi.fail_always = True
    assert engine_cls._get_bi_encoder() is None
    bi.fail_always = False
    assert engine_cls._get_bi_encoder() is not None


# ---------------------------------------------------------------- Docling


class FakeConverter:
    built = 0
    active = 0
    peak = 0

    def __init__(self):
        type(self).built += 1

    def process_document(self, path):
        type(self).active += 1
        type(self).peak = max(type(self).peak, type(self).active)
        time.sleep(0.05)
        type(self).active -= 1
        return {"format": "PDF"}, f"# {path}"


@pytest.fixture
def fake_docling(monkeypatch):
    import qp_pipeline.docling_ocr as ocr

    conv = type("Conv", (FakeConverter,), {"built": 0, "active": 0, "peak": 0})
    monkeypatch.setattr(ocr, "PDFDocumentConverter", conv)
    models._reset_for_tests()
    yield conv
    models._reset_for_tests()


def test_docling_converter_is_built_once(fake_docling):
    assert models.get_docling_converter() is models.get_docling_converter()
    assert fake_docling.built == 1


def test_docling_conversions_never_overlap(fake_docling):
    conv = models.get_docling_converter()
    threads = [threading.Thread(target=conv.process_document, args=(f"f{i}.pdf",)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert fake_docling.peak == 1
    assert conv.process_document("x.pdf") == ({"format": "PDF"}, "# x.pdf")


def test_uploads_reuse_the_shared_converter(app_env, users, fake_docling):
    import io

    _, headers = users.create("alice")
    from fastapi.testclient import TestClient

    client = TestClient(app_env.app)
    for i in range(3):
        body = b"%PDF-1.7\n" + f"# Doc {i}\n\n{'unique words ' * 40}{i}".encode()
        assert (
            client.post(
                "/api/files/ingest", headers=headers, files={"file": (f"{i}.pdf", io.BytesIO(body))}
            ).status_code
            == 200
        )
    assert fake_docling.built == 1  # not one Docling pipeline per upload


# ------------------------------------------------------------------- preload


def test_preload_loads_everything_and_skips_failures(fake_st, fake_docling):
    bi, ce = fake_st
    ce.fail_always = True  # one failure must not stop the others
    models.preload_all()
    assert len(bi.instances) == 1 and fake_docling.built == 1 and ce.instances == []


@pytest.mark.parametrize(
    "value, expected", [("1", True), ("true", True), ("ON", True), ("0", False), ("", False), (None, False)]
)
def test_preload_flag(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("QP_PRELOAD", raising=False)
    else:
        monkeypatch.setenv("QP_PRELOAD", value)
    assert models.preload_enabled() is expected


def test_startup_preloads_only_when_asked(app_env, monkeypatch):
    from fastapi.testclient import TestClient

    calls = []
    monkeypatch.setattr(models, "preload_in_background", lambda: calls.append(1))
    monkeypatch.delenv("QP_PRELOAD", raising=False)
    with TestClient(app_env.app):
        pass
    assert calls == []
    monkeypatch.setenv("QP_PRELOAD", "1")
    with TestClient(app_env.app):
        pass
    assert calls == [1]


def test_status_reports_device_and_loaded_models(app_env, client, users, fake_st):
    models.get_bi_encoder()
    _, headers = users.create("alice")
    body = client.get("/api/status", headers=headers).json()
    assert body["models"]["device"] in ("cpu", "cuda", "mps") or body["models"]["device"].startswith("cuda")
    assert [m["kind"] for m in body["models"]["loaded"]] == ["bi-encoder"]

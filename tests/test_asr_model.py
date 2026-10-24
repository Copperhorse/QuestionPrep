"""qp_voice.asr_model: where the speech model is loaded from. Temp folders only: no model, no network."""

import pytest
from qp_voice.asr_model import ASR_FOLDER_NAME, ASR_REPO_ID, load_error_message, resolve_asr_model


def _model_folder(base):
    folder = base / ASR_FOLDER_NAME
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    return folder


def test_qp_asr_model_folder_wins_over_everything(tmp_path):
    custom = tmp_path / "my-asr"
    custom.mkdir()
    _model_folder(tmp_path)  # would also match, but the explicit setting comes first
    assert resolve_asr_model({"QP_ASR_MODEL": str(custom)}, cwd=tmp_path, root=tmp_path) == (str(custom), [str(custom)])


def test_qp_asr_model_can_be_a_hugging_face_id(tmp_path):
    assert resolve_asr_model({"QP_ASR_MODEL": "someone/their-asr"}, cwd=tmp_path, root=tmp_path) == (
        "someone/their-asr",
        [],
    )


def test_qp_asr_model_that_is_neither_folder_nor_id_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="neither an existing folder nor a Hugging Face repo id"):
        resolve_asr_model({"QP_ASR_MODEL": str(tmp_path / "missing")}, cwd=tmp_path, root=tmp_path)
    with pytest.raises(FileNotFoundError):
        resolve_asr_model({"QP_ASR_MODEL": "justaname"}, cwd=tmp_path, root=tmp_path)


def test_folder_in_the_working_directory_is_used(tmp_path):
    cwd, root = tmp_path / "cwd", tmp_path / "root"
    cwd.mkdir(), root.mkdir()
    folder = _model_folder(cwd)
    assert resolve_asr_model({}, cwd=cwd, root=root)[0] == str(folder)


def test_folder_at_the_repository_root_is_used_when_the_working_directory_has_none(tmp_path):
    cwd, root = tmp_path / "elsewhere", tmp_path / "root"
    cwd.mkdir(), root.mkdir()
    folder = _model_folder(root)
    model, tried = resolve_asr_model({}, cwd=cwd, root=root)
    assert model == str(folder) and tried[0] == str(cwd / ASR_FOLDER_NAME)


def test_a_folder_without_config_is_ignored_and_the_hub_id_is_the_fallback(tmp_path):
    (tmp_path / ASR_FOLDER_NAME).mkdir()  # an empty or partly downloaded folder
    model, tried = resolve_asr_model({}, cwd=tmp_path, root=tmp_path)
    assert model == ASR_REPO_ID == "Qwen/Qwen3-ASR-0.6B" and len(tried) == 2


def test_the_error_message_says_what_was_tried_and_how_to_fix_it():
    msg = load_error_message(ASR_REPO_ID, ["/a/Qwen3-ASR-0.6B", "/b/Qwen3-ASR-0.6B"], OSError("404"))
    assert "/a/Qwen3-ASR-0.6B" in msg and "/b/Qwen3-ASR-0.6B" in msg and "QP_ASR_MODEL" in msg and "OSError: 404" in msg


def test_a_failed_load_raises_the_helpful_error(monkeypatch, tmp_path):
    from qp_voice import speech_to_text as stt

    def boom(model_id, **kwargs):
        raise OSError(f"{model_id} is not a local folder")

    monkeypatch.setenv("QP_ASR_MODEL", "someone/their-asr")
    monkeypatch.setattr(stt.Qwen3ASRModel, "from_pretrained", staticmethod(boom))
    with pytest.raises(RuntimeError, match="Could not load the speech model 'someone/their-asr'") as exc:
        stt.SpeechToText()
    assert "QP_ASR_MODEL" in str(exc.value) and isinstance(exc.value.__cause__, OSError)


def test_speech_to_text_passes_the_resolved_model_and_cpu_settings(monkeypatch):
    from qp_voice import speech_to_text as stt

    seen = {}

    def fake(model_id, **kwargs):
        seen.update(model_id=model_id, **kwargs)
        return object()

    monkeypatch.setenv("QP_ASR_MODEL", "someone/their-asr")
    monkeypatch.setattr(stt.Qwen3ASRModel, "from_pretrained", staticmethod(fake))
    stt.SpeechToText()
    assert seen["model_id"] == "someone/their-asr" and seen["device_map"] == "cpu"

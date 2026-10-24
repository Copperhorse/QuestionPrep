"""qp_core.env: the stdlib .env loader. Uses tmp files and monkeypatch only; never reads a real .env."""

import os

import pytest
from qp_core.env import find_dotenv, load_dotenv, parse_dotenv


def test_parse_handles_comments_quotes_export_and_blank_lines():
    text = """
# a comment
QP_VERIFY_JUDGE=d1
export LIQUID_API_KEY = "liquid_abc"
SINGLE='quoted value'
WITH_COMMENT=value # trailing
EMPTY=
not a line
9BAD=1
"""
    assert parse_dotenv(text) == {
        "QP_VERIFY_JUDGE": "d1",
        "LIQUID_API_KEY": "liquid_abc",
        "SINGLE": "quoted value",
        "WITH_COMMENT": "value",
        "EMPTY": "",
    }


def test_values_with_equals_signs_and_hashes_inside_quotes_are_kept():
    assert parse_dotenv('URL=https://x.test/?a=b&c=d\nTOKEN="a # b"') == {
        "URL": "https://x.test/?a=b&c=d",
        "TOKEN": "a # b",
    }


@pytest.fixture
def clean(monkeypatch):
    for k in ("QP_NO_DOTENV", "QP_ENV_FILE", "FOO_A", "FOO_B"):
        monkeypatch.delenv(k, raising=False)


def test_load_sets_missing_variables_and_never_overrides(tmp_path, monkeypatch, clean):
    f = tmp_path / ".env"
    f.write_text("FOO_A=from-file\nFOO_B=from-file\n")
    monkeypatch.setenv("FOO_B", "from-shell")
    assert load_dotenv(f) == ["FOO_A"]
    assert os.environ["FOO_A"] == "from-file" and os.environ["FOO_B"] == "from-shell"
    monkeypatch.delenv("FOO_A")


def test_no_dotenv_switch_turns_loading_off(tmp_path, monkeypatch, clean):
    f = tmp_path / ".env"
    f.write_text("FOO_A=x\n")
    monkeypatch.setenv("QP_NO_DOTENV", "1")
    assert load_dotenv(f) == [] and "FOO_A" not in os.environ


def test_missing_file_is_not_an_error(tmp_path, clean):
    assert load_dotenv(tmp_path / "absent.env") == []


def test_qp_env_file_selects_the_file(tmp_path, monkeypatch, clean):
    f = tmp_path / "custom.env"
    f.write_text("FOO_A=custom\n")
    monkeypatch.setenv("QP_ENV_FILE", str(f))
    assert find_dotenv() == f
    assert load_dotenv() == ["FOO_A"]
    monkeypatch.delenv("FOO_A")


def test_values_are_never_logged(tmp_path, monkeypatch, clean, caplog):
    f = tmp_path / ".env"
    f.write_text("FOO_A=super-secret-value\n")
    with caplog.at_level("INFO", logger="qp_core.env"):
        load_dotenv(f)
    monkeypatch.delenv("FOO_A")
    assert "FOO_A" in caplog.text and "super-secret-value" not in caplog.text

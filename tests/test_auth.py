import base64
import hashlib
import hmac
import json
import time

from qp_core import auth

SECRET = b"unit-test-secret"


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _forge(header: dict, payload: dict, secret: bytes = SECRET, sign: bool = True) -> str:
    head = _b64(json.dumps(header).encode())
    body = _b64(json.dumps(payload).encode())
    sig = hmac.new(secret, f"{head}.{body}".encode(), hashlib.sha256).digest() if sign else b""
    return f"{head}.{body}.{_b64(sig)}"


def _claims(**over):
    now = int(time.time())
    return {"sub": "user-1", "iat": now, "exp": now + 60, **over}


def test_roundtrip():
    token = auth.create_token("user-1", SECRET)
    assert auth.verify_token(token, SECRET) == "user-1"


def test_wrong_secret_rejected():
    token = auth.create_token("user-1", SECRET)
    assert auth.verify_token(token, b"another-secret") is None


def test_expired_rejected():
    token = auth.create_token("user-1", SECRET, ttl=-10)
    assert auth.verify_token(token, SECRET) is None


def test_tampered_payload_rejected():
    head, body, sig = auth.create_token("user-1", SECRET).split(".")
    evil = _b64(json.dumps(_claims(sub="admin")).encode())
    assert auth.verify_token(f"{head}.{evil}.{sig}", SECRET) is None


def test_tampered_signature_rejected():
    head, body, sig = auth.create_token("user-1", SECRET).split(".")
    flipped = ("A" if sig[0] != "A" else "B") + sig[1:]
    assert auth.verify_token(f"{head}.{body}.{flipped}", SECRET) is None


def test_alg_none_rejected():
    token = _forge({"alg": "none", "typ": "JWT"}, _claims(), sign=False)
    assert auth.verify_token(token, SECRET) is None


def test_alg_none_with_valid_hmac_still_rejected():
    # The header's own alg claim must never be trusted, even if the signature matches.
    token = _forge({"alg": "none", "typ": "JWT"}, _claims())
    assert auth.verify_token(token, SECRET) is None


def test_other_alg_rejected():
    token = _forge({"alg": "HS512", "typ": "JWT"}, _claims())
    assert auth.verify_token(token, SECRET) is None


def test_forged_hs256_with_correct_secret_is_valid():
    # Sanity check for the helper above: a properly built token verifies.
    assert auth.verify_token(_forge({"alg": "HS256", "typ": "JWT"}, _claims()), SECRET) == "user-1"


def test_missing_or_bad_sub_rejected():
    hdr = {"alg": "HS256", "typ": "JWT"}
    for sub in (None, "", 123, ["x"]):
        claims = _claims()
        claims["sub"] = sub
        assert auth.verify_token(_forge(hdr, claims), SECRET) is None
    claims = _claims()
    del claims["sub"]
    assert auth.verify_token(_forge(hdr, claims), SECRET) is None


def test_missing_exp_rejected():
    claims = _claims()
    del claims["exp"]
    assert auth.verify_token(_forge({"alg": "HS256", "typ": "JWT"}, claims), SECRET) is None


def test_garbage_rejected():
    for junk in ("", "abc", "a.b", "a.b.c.d", "....", "mock-jwt-token", "\x00.\x00.\x00"):
        assert auth.verify_token(junk, SECRET) is None


def test_load_secret_prefers_env(monkeypatch, tmp_path):
    monkeypatch.setenv("QP_JWT_SECRET", "from-env")
    assert auth.load_secret(tmp_path) == b"from-env"
    assert not (tmp_path / ".jwt_secret").exists()


def test_load_secret_generates_once_and_persists(monkeypatch, tmp_path):
    monkeypatch.delenv("QP_JWT_SECRET", raising=False)
    first = auth.load_secret(tmp_path)
    assert len(first) >= 32
    assert auth.load_secret(tmp_path) == first
    assert oct((tmp_path / ".jwt_secret").stat().st_mode & 0o777) == "0o600"

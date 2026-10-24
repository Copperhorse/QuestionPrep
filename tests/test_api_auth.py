import re

import pytest
from fastapi.routing import APIRoute
from qp_core.auth import create_token

# Routes that are intentionally reachable without a token. Anything else under /api must 401.
PUBLIC_API = {
    ("GET", "/api/status"),
    ("POST", "/api/auth/signup"),
    ("POST", "/api/auth/login"),
}


def _api_routes(main):
    for route in main.app.routes:
        if isinstance(route, APIRoute) and route.path.startswith("/api/"):
            for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
                yield method, route.path


def _concrete(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "some-id", path)


def test_the_route_inventory_is_not_empty(app_env):
    routes = set(_api_routes(app_env))
    assert len(routes) >= 15
    assert PUBLIC_API <= routes  # the allowlist can't silently rot


def test_every_protected_route_rejects_anonymous_requests(app_env, client):
    """Enumerates the real router, so a newly added route is covered automatically."""
    failures = []
    for method, path in _api_routes(app_env):
        if (method, path) in PUBLIC_API:
            continue
        resp = client.request(method, _concrete(path), json={})
        if resp.status_code != 401:
            failures.append(f"{method} {path} -> {resp.status_code}")
        assert resp.headers.get("www-authenticate") == "Bearer" or resp.status_code != 401
    assert not failures, "routes reachable without a token:\n" + "\n".join(failures)


@pytest.mark.parametrize(
    "header",
    [
        {"Authorization": "Bearer mock-jwt-token"},  # the pre-Phase-1 token still sitting in browsers
        {"Authorization": "Bearer "},
        {"Authorization": "Bearer"},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "token abc"},
        {"Authorization": "Bearer a.b.c"},
    ],
)
def test_malformed_credentials_are_rejected(client, header):
    assert client.get("/api/files", headers=header).status_code == 401


def test_expired_token_is_rejected(app_env, client, users):
    uid, _ = users.create("alice")
    token = create_token(uid, app_env.JWT_SECRET, ttl=-5)
    assert client.get("/api/files", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_token_signed_with_another_secret_is_rejected(app_env, client, users):
    uid, _ = users.create("alice")
    token = create_token(uid, b"someone-elses-secret")
    assert client.get("/api/files", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_token_for_a_deleted_account_is_rejected(app_env, client, users):
    uid, headers = users.create("alice")
    assert client.get("/api/files", headers=headers).status_code == 200
    assert app_env.db.delete_user(uid)
    assert client.get("/api/files", headers=headers).status_code == 401


def test_bearer_scheme_is_case_insensitive(client, users):
    _, headers = users.create("alice")
    lowered = {"Authorization": headers["Authorization"].replace("Bearer", "bearer")}
    assert client.get("/api/files", headers=lowered).status_code == 200


def test_public_routes_stay_public(client):
    assert client.get("/api/status").status_code == 200
    for page in ("/", "/login", "/profile", "/interview", "/session", "/companion", "/sw.js"):
        assert client.get(page).status_code == 200, page


def test_anonymous_status_is_minimal(client):
    assert client.get("/api/status").json() == {"llm_server_running": False}


def test_signed_in_status_adds_counts_but_no_user_data(client, users):
    _, headers = users.create("alice")
    body = client.get("/api/status", headers=headers).json()
    assert set(body) == {"llm_server_running", "active_enrichments", "sessions_with_asr", "active_sessions", "models"}
    assert set(body["models"]) == {"device", "loaded"}  # no paths, ids or user data


# --------------------------------------------------------------- signup / login


def _signup(client, name="alice", pw="a-good-password"):
    return client.post("/api/auth/signup", json={"username": name, "email": f"{name}@example.com", "password": pw})


def _login(client, name="alice", pw="a-good-password"):
    return client.post("/api/auth/login", json={"email": f"{name}@example.com", "password": pw})


def test_signup_login_and_profile_flow(client):
    assert _signup(client).status_code == 200
    res = _login(client)
    assert res.status_code == 200
    body = res.json()
    assert body["user"]["username"] == "alice" and "password_hash" not in body["user"]
    prof = client.get("/api/auth/profile", headers={"Authorization": f"Bearer {body['token']}"})
    assert prof.status_code == 200 and prof.json()["profile"]["user_id"] == body["user"]["user_id"]


def test_duplicate_signup_is_rejected(client):
    assert _signup(client).status_code == 200
    assert _signup(client).status_code == 400


def test_login_failures_are_indistinguishable(client):
    _signup(client)
    wrong_pw = _login(client, pw="nope")
    no_user = _login(client, name="ghost", pw="nope")
    assert wrong_pw.status_code == no_user.status_code == 401
    assert wrong_pw.json() == no_user.json() == {"detail": "Invalid email or password"}


def test_login_uses_the_email_not_the_username(client):
    _signup(client, "alice")
    by_email = client.post("/api/auth/login", json={"email": "alice@example.com", "password": "a-good-password"})
    assert by_email.status_code == 200
    # the username is only a display name now
    assert client.post("/api/auth/login", json={"username": "alice", "password": "a-good-password"}).status_code == 422
    assert client.post("/api/auth/login", json={"email": "alice", "password": "a-good-password"}).status_code == 401


@pytest.mark.parametrize("typed", ["ALICE@example.com", "  alice@example.com  ", "Alice@Example.COM"])
def test_email_is_case_and_whitespace_insensitive(client, typed):
    _signup(client, "alice")
    assert client.post("/api/auth/login", json={"email": typed, "password": "a-good-password"}).status_code == 200


def test_signup_stores_the_email_normalised(client, app_env):
    client.post(
        "/api/auth/signup", json={"username": "alice", "email": "  Alice@Example.COM ", "password": "pw-alice-123"}
    )
    assert app_env.db.get_user_by_username("alice")["email"] == "alice@example.com"


def test_same_email_in_another_case_cannot_register_twice(client):
    assert (
        client.post(
            "/api/auth/signup", json={"username": "a1", "email": "same@example.com", "password": "pw-12345678"}
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/auth/signup", json={"username": "a2", "email": "SAME@example.com", "password": "pw-12345678"}
        ).status_code
        == 400
    )


@pytest.mark.parametrize(
    "bad", ["", "alice", "alice@", "@example.com", "a b@example.com", "alice@example", "x" * 250 + "@example.com"]
)
def test_signup_rejects_invalid_emails(client, bad):
    res = client.post("/api/auth/signup", json={"username": "alice", "email": bad, "password": "pw-alice-123"})
    assert res.status_code == 422


def test_email_can_be_changed_and_is_then_the_login(client, app_env):
    _signup(client, "alice")
    token = _login(client).json()
    headers = {"Authorization": f"Bearer {token['token']}"}
    uid = token["user"]["user_id"]
    assert (
        client.put(
            f"/api/users/{uid}/email", headers=headers, json={"new_email": "New.Address@Example.com"}
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/auth/login", json={"email": "new.address@example.com", "password": "a-good-password"}
        ).status_code
        == 200
    )
    assert _login(client).status_code == 401  # the old address no longer works


def test_email_change_rejects_invalid_and_taken_addresses(client):
    _signup(client, "alice")
    _signup(client, "bob")
    token = _login(client, "alice").json()
    headers = {"Authorization": f"Bearer {token['token']}"}
    uid = token["user"]["user_id"]
    assert client.put(f"/api/users/{uid}/email", headers=headers, json={"new_email": "nope"}).status_code == 422
    assert (
        client.put(f"/api/users/{uid}/email", headers=headers, json={"new_email": "BOB@example.com"}).status_code == 409
    )


def test_legacy_mixed_case_emails_can_still_log_in(client, app_env):
    """Accounts created before emails were normalised may be stored with capitals."""
    uid = app_env.db.create_user("legacy", "legacy@example.com", "pw-legacy-123")
    with app_env.db._connection() as con:
        con.execute("UPDATE users SET email = 'Legacy@Example.com' WHERE user_id = ?", (uid,))
    assert (
        client.post("/api/auth/login", json={"email": "legacy@example.com", "password": "pw-legacy-123"}).status_code
        == 200
    )
    assert (
        client.post(
            "/api/auth/signup", json={"username": "other", "email": "LEGACY@example.com", "password": "pw-12345678"}
        ).status_code
        == 400
    )


def test_token_is_bound_to_the_user_who_logged_in(client):
    _signup(client, "alice")
    _signup(client, "bob")
    tok = _login(client, "alice").json()["token"]
    prof = client.get("/api/auth/profile", headers={"Authorization": f"Bearer {tok}"}).json()["profile"]
    assert prof["username"] == "alice"


def test_login_is_rate_limited(app_env, client, monkeypatch):
    monkeypatch.setattr(app_env.limiter, "enabled", True)
    app_env.limiter.reset()
    try:
        _signup(client)
        codes = [_login(client, pw="wrong").status_code for _ in range(12)]
    finally:
        app_env.limiter.reset()
    assert codes[:9] == [401] * 9  # signup used none of the login budget; 10/min allowed
    assert 429 in codes
    assert codes.index(429) <= 10


def test_signup_is_rate_limited(app_env, client, monkeypatch):
    monkeypatch.setattr(app_env.limiter, "enabled", True)
    app_env.limiter.reset()
    try:
        codes = [_signup(client, f"user{i}").status_code for i in range(7)]
    finally:
        app_env.limiter.reset()
    assert codes[:5] == [200] * 5 and codes[5:] == [429, 429]


# ---------------------------------------------------------- pages and assets


def test_login_page_links_the_scripts_and_fields_the_login_code_needs(client):
    html = client.get("/login").text
    assert 'id="login-email"' in html and 'id="login-username"' not in html
    js = client.get("/static/js/app.js").text
    assert 'getElementById("login-email")' in js
    import re

    assert re.search(r'src="/static/js/app\.js\?v=[0-9a-f]+"', html)  # versioned: stale caches can't win


def test_every_element_id_read_by_the_auth_code_exists_in_the_page(client):
    import re

    js = client.get("/static/js/app.js").text
    html = client.get("/login").text
    auth_section = js[js.index("AUTHENTICATION LOGIC") : js.index("PIPELINE") if "PIPELINE" in js else len(js)]
    ids = set(re.findall(r'getElementById\("((?:login|signup)-[a-z-]+)"\)', auth_section))
    assert {"login-email", "login-password", "signup-username", "signup-email", "signup-password"} <= ids
    for element_id in ids:
        assert f'id="{element_id}"' in html, element_id


def test_all_pages_use_versioned_local_assets(client):
    import re

    for page in ("/", "/login", "/profile", "/interview", "/session", "/companion"):
        html = client.get(page).text
        assert "{{" not in html, page  # template fully rendered
        for url in re.findall(r'(?:src|href)="(/static/(?:js|css)/[^"]+)"', html):
            assert "?v=" in url or "ort.min.js" in url, (page, url)

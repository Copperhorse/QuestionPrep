"""Task 2.7: /api/events needs a single-use ticket and only carries lines meant for the caller."""

import asyncio
import re
import threading
import time

import httpx
import pytest
import uvicorn


@pytest.fixture
def main(app_env):
    app_env._sse_clients.clear()
    app_env._sse_tickets.clear()
    yield app_env
    app_env._sse_clients.clear()
    app_env._sse_tickets.clear()


@pytest.fixture
def live(main):
    """The real app on a real socket. Starlette's TestClient buffers whole responses, so it
    cannot read an endless event stream; uvicorn in a thread can."""
    config = uvicorn.Config(main.app, host="127.0.0.1", port=0, log_level="warning", timeout_graceful_shutdown=1)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    assert server.started, "uvicorn did not start"
    port = server.servers[0].sockets[0].getsockname()[1]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5) as http:
        yield http
    server.should_exit = True
    thread.join(timeout=10)


def ticket_for(client, headers):
    res = client.post("/api/events/ticket", headers=headers)
    assert res.status_code == 200, res.text
    return res.json()["ticket"]


# ---------------------------------------------------------------- authentication


def test_anonymous_connection_is_rejected(main, live):
    # `live` (real socket, 10 s client timeout): if the endpoint ever opened the stream for an
    # anonymous caller this would time out instead of hanging the suite.
    res = live.get("/api/events")
    assert res.status_code == 401 and res.headers["www-authenticate"] == "Bearer"
    assert main._sse_clients == {}  # nothing subscribed


@pytest.mark.parametrize("query", ["?ticket=", "?ticket=made-up", "?ticket=../../etc/passwd"])
def test_bad_tickets_are_rejected(main, live, query):
    assert live.get("/api/events" + query).status_code == 401


def test_issuing_a_ticket_requires_login(client):
    assert client.post("/api/events/ticket").status_code == 401
    assert client.post("/api/events/ticket", headers={"Authorization": "Bearer mock-jwt-token"}).status_code == 401


def test_ticket_shape(main, client, users):
    uid, headers = users.create("alice")
    body = client.post("/api/events/ticket", headers=headers).json()
    assert set(body) == {"ticket", "expires_in"} and body["expires_in"] == 30
    assert len(body["ticket"]) >= 32 and re.fullmatch(r"[A-Za-z0-9_-]+", body["ticket"])
    assert main._sse_tickets[body["ticket"]][0] == uid


def test_tickets_are_unique(main, client, users):
    _, headers = users.create("alice")
    assert len({ticket_for(client, headers) for _ in range(5)}) == 5


def test_a_ticket_works_once(main, users, live):
    _, headers = users.create("alice")
    t = ticket_for(live, headers)
    with live.stream("GET", f"/api/events?ticket={t}") as first:
        assert first.status_code == 200
        assert first.headers["content-type"].startswith("text/event-stream")
    assert live.get(f"/api/events?ticket={t}").status_code == 401  # burned


def test_an_expired_ticket_is_rejected_and_a_fresh_one_works(main, users, live, monkeypatch):
    _, headers = users.create("alice")
    stale = ticket_for(live, headers)
    real_time = time.time
    monkeypatch.setattr(main.time, "time", lambda: real_time() + main.SSE_TICKET_TTL_S + 1)
    assert live.get(f"/api/events?ticket={stale}").status_code == 401
    monkeypatch.setattr(main.time, "time", real_time)  # "reconnect": ask for a new ticket
    with live.stream("GET", f"/api/events?ticket={ticket_for(live, headers)}") as ok:
        assert ok.status_code == 200


def test_a_ticket_for_a_deleted_account_is_rejected(main, client, users):
    uid, headers = users.create("alice")
    t = ticket_for(client, headers)
    main.db.delete_user(uid)
    assert client.get(f"/api/events?ticket={t}").status_code == 401


def test_a_normal_bearer_token_also_opens_the_stream(main, users, live):
    _, headers = users.create("alice")
    with live.stream("GET", "/api/events", headers=headers) as r:
        assert r.status_code == 200


def test_outstanding_tickets_per_user_are_capped_and_expired_ones_purged(main, users, monkeypatch):
    uid, _ = users.create("alice")
    other, _ = users.create("bob")
    keep = main._issue_sse_ticket(other)
    issued = [main._issue_sse_ticket(uid) for _ in range(main.SSE_MAX_TICKETS_PER_USER + 5)]
    mine = [t for t, (u, _) in main._sse_tickets.items() if u == uid]
    assert len(mine) == main.SSE_MAX_TICKETS_PER_USER
    assert issued[-1] in main._sse_tickets and issued[0] not in main._sse_tickets  # oldest evicted
    assert keep in main._sse_tickets  # another user's ticket is untouched

    real_time = time.time
    monkeypatch.setattr(main.time, "time", lambda: real_time() + 1000)
    main._issue_sse_ticket(uid)
    assert len(main._sse_tickets) == 1  # everything else had expired and was dropped


def test_ticket_endpoint_is_rate_limited(main, client, users, monkeypatch):
    _, headers = users.create("alice")
    monkeypatch.setattr(main.limiter, "enabled", True)
    main.limiter.reset()
    try:
        codes = [client.post("/api/events/ticket", headers=headers).status_code for _ in range(62)]
    finally:
        main.limiter.reset()
    assert codes[:60] == [200] * 60 and 429 in codes


# ------------------------------------------------------------------ scoping (logic)


def _queues(main, **users):
    qs = {}
    for name, uid in users.items():
        q = asyncio.Queue(maxsize=200)
        main._sse_clients[q] = uid
        qs[name] = q
    return qs


def _drain(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def test_scoping_exactly(main):
    qs = _queues(main, a1="alice", a2="alice", b="bob")

    async def run():
        await main.broadcast("for-alice", "alice")
        await main.broadcast("for-bob", "bob")
        await main.broadcast("for-all")

    asyncio.run(run())
    assert _drain(qs["a1"]) == ["for-alice", "for-all"]
    assert _drain(qs["a2"]) == ["for-alice", "for-all"]  # every tab of the same user
    assert _drain(qs["b"]) == ["for-bob", "for-all"]


def test_full_queues_are_dropped(main):
    q = asyncio.Queue(maxsize=1)
    main._sse_clients[q] = "alice"

    async def run():
        await main.broadcast("one", "alice")
        await main.broadcast("two", "alice")  # queue full -> subscriber dropped

    asyncio.run(run())
    assert q not in main._sse_clients


# --------------------------------------------- scoping over real streams (two clients)


def _next_data(lines):
    for line in lines:
        if line.startswith("data: "):
            return line[len("data: ") :]


def _wait_for_subscribers(main, n):
    deadline = time.time() + 5
    while len(main._sse_clients) < n and time.time() < deadline:
        time.sleep(0.02)
    assert len(main._sse_clients) == n


def test_user_a_never_receives_user_b_ingest_lines_over_http(main, users, live):
    a, ha = users.create("alice")
    b, hb = users.create("bob")
    ta, tb = ticket_for(live, ha), ticket_for(live, hb)
    with live.stream("GET", f"/api/events?ticket={ta}") as sa, live.stream("GET", f"/api/events?ticket={tb}") as sb:
        lines_a, lines_b = sa.iter_lines(), sb.iter_lines()
        _wait_for_subscribers(main, 2)
        assert sorted(main._sse_clients.values()) == sorted([a, b])

        main.emit("[INFO] ingest: ✓ bobs-private-notes.pdf ingested — file_id 1234abcd", b)
        main.emit("[INFO] llm: ✓ LLM server ready after 3s")  # a system line, for everybody

        # bob gets his line first, then the system line
        assert _next_data(lines_b) == "[INFO] ingest: ✓ bobs-private-notes.pdf ingested — file_id 1234abcd"
        assert _next_data(lines_b) == "[INFO] llm: ✓ LLM server ready after 3s"
        # alice's FIRST message is the system line: bob's line was never sent to her
        assert _next_data(lines_a) == "[INFO] llm: ✓ LLM server ready after 3s"


def test_reconnecting_with_a_new_ticket_resumes_the_feed(main, users, live):
    a, ha = users.create("alice")
    old_ticket = ticket_for(live, ha)
    with live.stream("GET", f"/api/events?ticket={old_ticket}") as first:
        assert first.status_code == 200
        _wait_for_subscribers(main, 1)
    assert live.get(f"/api/events?ticket={old_ticket}").status_code == 401  # dropped connection, spent ticket
    with live.stream("GET", f"/api/events?ticket={ticket_for(live, ha)}") as second:
        lines = second.iter_lines()
        deadline = time.time() + 5
        while a not in main._sse_clients.values() and time.time() < deadline:
            time.sleep(0.02)
        main.emit("[INFO] sessions: ✓ New session abcd1234 started", a)
        assert _next_data(lines) == "[INFO] sessions: ✓ New session abcd1234 started"


# ------------------------------------------------- what the app emits, and to whom


@pytest.fixture
def captured(main, monkeypatch):
    log = []

    async def fake_broadcast(message, user_id=None):
        log.append((message, user_id))

    monkeypatch.setattr(main, "broadcast", fake_broadcast)
    monkeypatch.setattr(main, "emit", lambda message, user_id=None: log.append((message, user_id)))
    return log


def test_session_lines_are_addressed_to_the_owner(main, client, users, captured):
    from conftest import seed_file

    uid, headers = users.create("alice")
    fid = seed_file(main.db, uid)
    sid = client.post("/api/interview/start", headers=headers, json={"file_id": fid}).json()["session_id"]
    client.delete(f"/api/interview/{sid}", headers=headers)
    session_lines = [(m, u) for m, u in captured if "sessions:" in m]
    assert len(session_lines) == 2 and all(u == uid for _, u in session_lines)
    assert all(sid[:8] in m for m, _ in session_lines)


def test_pruned_session_line_is_addressed_to_the_owner(main, client, users, captured):
    from conftest import seed_file

    uid, headers = users.create("alice")
    sid = client.post("/api/interview/start", headers=headers, json={"file_id": seed_file(main.db, uid)}).json()[
        "session_id"
    ]
    main._session_last_active[sid] = 0
    asyncio.run(main._prune_expired_sessions())
    assert [(m, u) for m, u in captured if "pruned" in m] == [
        (f"[WARNING] sessions: ■ Session {sid[:8]} pruned (TTL expired)", uid)
    ]


def test_tts_line_is_addressed_to_the_caller(main, client, users, captured, monkeypatch):
    class Wav:
        def read(self):
            return b"RIFF" + b"\0" * 2048

    class FakeTTS:
        def generate_wav_bytes(self, text):
            return Wav()

    uid, headers = users.create("alice")
    monkeypatch.setattr(main, "get_tts", lambda: FakeTTS())
    assert client.post("/api/tts", headers=headers, json={"text": "hello"}).status_code == 200
    assert [(m, u) for m, u in captured if "tts: ✓ Generated" in m] == [("[INFO] tts: ✓ Generated 2 KB of audio", uid)]


PRIVATE = re.compile(r"\.pdf|\.gguf|/home/|/media/|[0-9a-f]{8}-[0-9a-f]{4}|data/|PID", re.IGNORECASE)


def test_system_lines_never_contain_file_names_paths_or_ids(main, monkeypatch, tmp_path, captured):
    """Drive every llama-lifecycle path and check every line emitted without a user."""
    import subprocess

    # 1. command missing
    monkeypatch.setattr(main.shutil, "which", lambda name: None)
    main._ensure_llama_running()
    # 2. model file missing
    monkeypatch.setattr(main.shutil, "which", lambda name: "/usr/bin/llama")
    monkeypatch.setattr(main, "LLAMA_MODEL", tmp_path / "Secret-Model-Q8.gguf")
    monkeypatch.setattr(main, "_llama_is_healthy", lambda: False)
    main._ensure_llama_running()
    # 3. process dies immediately
    (tmp_path / "Secret-Model-Q8.gguf").write_text("x")
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    monkeypatch.setattr(main, "LLAMA_LOG", tmp_path / "server_log.txt")

    class Dead:
        pid = 4242

        def poll(self):
            return 1

        def terminate(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: Dead())
    monkeypatch.setattr(main.subprocess, "Popen", lambda *a, **k: Dead())
    main._ensure_llama_running()
    # 4. stop
    main._llm_process = None

    system_lines = [m for m, u in captured if u is None]
    assert system_lines, "expected some system lines"
    for line in system_lines:
        assert not PRIVATE.search(line), line


def test_ingest_and_enrichment_lines_are_never_system_wide(main, users, captured, monkeypatch):
    import io

    class Stub:
        def process_document(self, path):
            return {}, "# T\n\n" + "Mitosis divides one cell into two identical cells. " * 8

    monkeypatch.setattr(main.models, "get_docling_converter", lambda: Stub())
    uid, headers = users.create("alice")
    from fastapi.testclient import TestClient

    with TestClient(main.app) as client:
        client.post(
            "/api/files/ingest",
            headers=headers,
            files={"file": ("secret-name.pdf", io.BytesIO(b"%PDF-1.7\nx"), "application/pdf")},
        )
    lines = [(m, u) for m, u in captured if "ingest:" in m]
    assert lines and all(u == uid for _, u in lines)
    assert not [m for m, u in captured if u is None and "secret-name" in m]

"""Needs a running `llama serve` on LLAMA_HOST:LLAMA_PORT (default localhost:8080). Run with: pytest -m llm"""

import os

import httpx
import pytest

pytestmark = pytest.mark.llm

BASE = f"http://{os.environ.get('LLAMA_HOST', 'localhost')}:{os.environ.get('LLAMA_PORT', '8080')}/v1"


@pytest.fixture(scope="module")
def server():
    try:
        httpx.get(f"{BASE}/models", timeout=3).raise_for_status()
    except Exception as e:
        pytest.skip(f"no llama server at {BASE}: {e}")


def test_chat_completion_returns_content(server):
    r = httpx.post(
        f"{BASE}/chat/completions",
        json={"model": "any", "messages": [{"role": "user", "content": "Reply with the word OK."}], "max_tokens": 512},
        timeout=120,
    )
    r.raise_for_status()
    msg = r.json()["choices"][0]["message"]
    assert (msg.get("content") or "").strip()

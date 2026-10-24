"""A tiny OpenAI-compatible server for testing the LLM client against real HTTP behaviour
(hangs, 5xx, garbage, reasoning fields) without a llama server."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

QUOTE = "Mitosis is cell division. Mitosis is cell division."  # a verbatim slice of the seeded chunk

METADATA = {
    "summary": "Mitosis divides one cell into two identical cells. It proceeds through four phases.",
    "tags": ["mitosis"],
    "triplets": [{"subject": "mitosis", "predicate": "divides", "object": "cell"}],
}
QUESTIONS = {"qa_pairs": [{"question": "What does mitosis produce?", "source_quote": QUOTE, "difficulty": "Easy"}]}
ANSWER = "Mitosis is cell division that produces two identical cells."


def _kind(body: dict) -> str:
    # Told apart by what the prompt asks for, not by wording, so every prompt set is recognised.
    system = body["messages"][0]["content"]
    user = body["messages"][-1]["content"]
    if "Knowledge Graph" in system:
        return "metadata"
    if "qa_pairs" in user:
        return "questions"
    return "answer"


class StubLLM:
    """mode: good | hang | garbage | 500 | 503 | 400 | 429 | reasoning | inline_think | truncated_think | length
    chat_modes maps a call kind ("metadata"/"questions"/"answer") to its own mode; models_mode
    controls GET /v1/models (default "ok")."""

    def __init__(self, mode="good", chat_modes=None, models_mode="ok", hang_seconds=3.0):
        self.mode, self.chat_modes, self.models_mode = mode, chat_modes or {}, models_mode
        self.hang_seconds = hang_seconds
        self.requests: list[dict] = []  # request bodies of /chat/completions
        self.models_calls = 0
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                stub.models_calls += 1
                if stub.models_mode == "hang":
                    time.sleep(stub.hang_seconds)
                if stub.models_mode in ("500", "503"):
                    return self._send(int(stub.models_mode), {"error": {"message": "loading model"}})
                self._send(200, {"object": "list", "data": [{"id": "stub", "object": "model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                stub.requests.append(body)
                kind = _kind(body)
                mode = stub.chat_modes.get(kind, stub.mode)
                if mode == "hang":
                    time.sleep(stub.hang_seconds)
                    return self._send(200, stub._completion("{}"))
                if mode in ("500", "503", "400", "429"):
                    return self._send(int(mode), {"error": {"message": f"stub {mode}", "type": "stub"}})
                self._send(200, stub._respond(kind, mode))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    # ------------------------------------------------------------------ payloads

    @staticmethod
    def _completion(content, reasoning=None, finish="stop", prompt_tokens=100, completion_tokens=50):
        message = {"role": "assistant", "content": content}
        if reasoning is not None:
            message["reasoning_content"] = reasoning
        return {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "stub",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    def _respond(self, kind, mode):
        good = {"metadata": json.dumps(METADATA), "questions": json.dumps(QUESTIONS), "answer": ANSWER}[kind]
        if mode == "good":
            return self._completion(good)
        if mode == "garbage":
            return self._completion("Sorry, I can't help with that. Here is some prose without any structure.")
        if mode == "reasoning":  # everything went into reasoning_content, content is empty
            return self._completion("", reasoning=good)
        if mode == "inline_think":
            return self._completion(f"<think>let me think about this carefully</think>\n{good}")
        if mode == "truncated_think":
            return self._completion("<think>still thinking and the budget ran out", finish="length")
        if mode == "length":
            return self._completion("", reasoning="thinking...", finish="length", completion_tokens=4596)
        raise ValueError(mode)

    # ------------------------------------------------------------------ lifecycle

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def chat_requests(self, kind=None):
        return [r for r in self.requests if kind in (None, _kind(r))]

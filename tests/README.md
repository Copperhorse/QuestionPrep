# tests/

```bash
uv run pytest              # default: no GPU, no LLM, ~40 s
uv run pytest -m gpu       # real bge / NLI scoring cases
node --test tests/js       # front-end logic (pytest also runs this)
```

## Writing tests

* Use the `app_env` / `client` / `users` fixtures for API tests; never point tests at `data/`.
* Starlette's `TestClient` cannot read endless streams; use the `live` fixture in `test_sse.py`.
* Do not `importlib.reload` project modules (it creates second copies of classes such as `LLMUnavailable`).
* For security checks, verify the test can fail: remove the check and see it go red.

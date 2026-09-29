# tests/

```bash
uv run pytest              # default: no GPU, no LLM, ~40 s
uv run pytest -m gpu       # real bge / NLI scoring cases
uv run pytest -m llm       # needs `llama serve` on :8080
node --test tests/js       # front-end logic (pytest also runs this)
```

## Files

| File | Covers |
|---|---|
| `conftest.py` | temp `QP_DATA_DIR`, fake bge / NLI models, fake Chroma indexer, `app_env` (orchestrator on a temp DB), `users` (accounts + auth headers), `seed_file()` |
| `llm_stub.py` | local OpenAI-compatible HTTP server (hangs, 5xx, garbage, reasoning-only output) |
| `test_auth.py` | token roundtrip, tampering, expiry, `alg:none`, secret handling |
| `test_ids_simhash.py`, `test_chunk_evaluator.py`, `test_markdown_chunker.py` | small units; chunker uses `golden/` files (`QP_UPDATE_GOLDEN=1` regenerates) |
| `test_db_manager.py` | schema, users, files, pending chunks, cascade delete, results, migrations |
| `test_logic_engine.py` | scoring branches and difficulty with fake encoders |
| `test_ingester.py` | ingest results with a stub converter |
| `test_api_auth.py`, `test_api_ownership.py` | 401 matrix built from the real router, two-user ownership matrix, rate limits |
| `test_api_files_and_interview.py`, `test_api_upload.py`, `test_api_session_results.py` | files, interview flow, upload validation and duplicates, persisted results |
| `test_deletion.py` | Chroma-first deletion, pending retries, reconcile (uses real Chroma in a temp dir) |
| `test_models_registry.py` | each model constructed once across all components |
| `test_llm_client.py` | timeouts, outage vs bad-output handling, token budgets |
| `test_sse.py` | tickets, per-user scoping over real streams (real uvicorn in a thread) |
| `test_scoring_real_models.py` | `-m gpu`: labelled cases; known misses are strict `xfail` |
| `test_llm_smoke.py` | `-m llm` |
| `test_js.py`, `js/` | runs the Node tests |

## Writing tests

* Use the `app_env` / `client` / `users` fixtures for API tests; never point tests at `data/`.
* Starlette's `TestClient` cannot read endless streams; use the `live` fixture in `test_sse.py`.
* Do not `importlib.reload` project modules (it creates second copies of classes such as `LLMUnavailable`).
* For security checks, verify the test can fail: remove the check and see it go red.

# apps/orchestrator

The web application: a FastAPI service that serves the pages, exposes the HTTP API and coordinates
the packages (`qp_core`, `qp_pipeline`, `qp_voice`) plus the `llama serve` child process.

```bash
uv run uvicorn apps.orchestrator.main:app --reload     # from the repo root
```

## Layout

```
apps/orchestrator/
├── main.py            the whole backend (routes, background tasks, llama lifecycle, SSE)
├── sw.js              service worker (served at /sw.js)
├── templates/         Jinja2 pages: index, auth, profile, interview, session, companion
├── static/
│   ├── css/           styles.css
│   ├── js/            app.js, interview.js, status-panel.js, auth-fetch.js, stress-detector files, vendored ONNX Runtime
│   ├── models/        tcn_audio_model.onnx (stress model run in the browser)
│   ├── icons/lucide/  SVG icons
│   └── manifest.json  PWA manifest
├── scripts/           download_icons.sh, install-onnx-local.sh (asset setup)
└── pyproject.toml
```

## `main.py` at a glance

| Section | What it does |
|---|---|
| Config | data dir (`QP_DATA_DIR`), llama settings, upload limit, JWT secret ([docs/configuration.md](../../docs/configuration.md)) |
| SSE | `broadcast` / `emit` (per-user scoping), ticket store, `/api/events`, `/api/status` |
| Sessions | in-memory `active_sessions`, 30-minute pruner that saves results before dropping |
| llama lifecycle | `_ensure_llama_running` (single-flight start + health check), stop on shutdown |
| Auth | `get_current_user` dependency, ownership helpers (`_require_file_owner`, `_get_owned_session`) |
| Deletion | `_delete_file_everywhere` (Chroma first) and `_retry_pending_deletions` |
| Background tasks | `run_ingestion_task`, `run_enrichment_task` |
| Routes | pages, auth, files, interview, voice ([docs/api.md](../../docs/api.md)) |

## Notes

* Blocking work (hashing, scoring, DB) runs in worker threads so the event loop stays free.
* Rate limiting uses `slowapi`; limits are decorators on the routes.
* Front-end details: [docs/frontend.md](../../docs/frontend.md).
* The asset scripts are only needed when refreshing vendored files:
  `bash scripts/download_icons.sh` (icons), `bash scripts/install-onnx-local.sh` (ONNX Runtime Web).

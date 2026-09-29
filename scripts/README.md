# scripts/

Operational scripts. Run them from the repository root.

| Script | Purpose |
|---|---|
| `enrichment.sh` | Run LLM enrichment on all pending files without the web app. Starts `llama serve` (or reuses a running one), waits until the model is loaded, runs `uv run -m qp_pipeline.Enricher`, and stops only the server it started. Env: `LLAMA_MODEL`, `LLAMA_HOST`, `LLAMA_PORT`, `LLAMA_NGL`, `LLAMA_REASONING_BUDGET`. |
| `reconcile_chroma.py` | Report SQLite ↔ Chroma drift; `--fix` deletes orphan embeddings. Exit code 0 consistent, 1 drift, 2 could not run. Stop the API before `--fix`. |
| `legacy/` | Old one-off maintenance scripts, kept for reference; **not maintained**. |

## `legacy/`

| File | What it did |
|---|---|
| `migrate_csv_to_db.py` | Rebuilt the database from `output/*.csv` (deletes `rag_staging.db` first!) |
| `delete_enrichment_data.py` | Wiped all enrichment data from a hard-coded database path |

Both are destructive and contain machine-specific paths; read before running.

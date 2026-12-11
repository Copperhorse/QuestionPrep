# data/

Runtime state written by the app. Everything here except this file is **git-ignored**; a fresh
clone starts empty and the app creates what it needs.

| Path | Created by | Contents |
|---|---|---|
| `rag_staging.db` | `DBManager` | SQLite: users, files, chunks, questions, results (see [docs/data-model.md](../docs/data-model.md)) |
| `chroma_store/` | `VectorIndexer` | ChromaDB persistent store, collection `qa_pairs` |
| `server_log.txt` | orchestrator | output of the `llama serve` process it started |
| `.jwt_secret` | `qp_core.auth` | token signing secret (0600); not needed if `QP_JWT_SECRET` is set |
| `<uuid>_<name>.pdf` | upload route | temporary upload, deleted after ingestion |

Back up `rag_staging.db` and `chroma_store/` together (stop the API first, or use
`sqlite3 rag_staging.db ".backup out.db"`). Use `scripts/reconcile_chroma.py` to check they agree.
Change the location with `QP_DATA_DIR` ([docs/configuration.md](../docs/configuration.md)).

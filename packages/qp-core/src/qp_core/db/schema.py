"""Table definitions and in-place migrations for the SQLite database."""

import sqlite3


def init_schema(db):
    with db._connection() as con:
        cur = con.cursor()

        cur.execute("""
            CREATE TABLE IF NOT EXISTS files (
                file_id TEXT PRIMARY KEY,
                file_path TEXT,
                file_name TEXT,
                simhash TEXT,
                format TEXT,
                title TEXT,
                author TEXT,
                creation_date TEXT,
                processed_at TEXT,
                content_length INTEGER,
                sha256 TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                file_id TEXT,
                chunk_index INTEGER,
                content TEXT,
                content_type TEXT,
                estimated_tokens INTEGER,
                section_header TEXT,
                parent_section TEXT,
                top_header TEXT,
                prev_chunk_id TEXT,
                next_chunk_id TEXT,
                quality_score REAL,
                should_use INTEGER DEFAULT 1,
                FOREIGN KEY(file_id) REFERENCES files(file_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunk_enrichments (
                chunk_id TEXT PRIMARY KEY,
                tags TEXT,
                triplets TEXT,
                summary TEXT,
                processed_at TEXT,
                FOREIGN KEY(chunk_id) REFERENCES chunks(chunk_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunk_questions (
                question_id TEXT PRIMARY KEY,
                chunk_id TEXT,
                question_text TEXT NOT NULL,
                answer_text TEXT NOT NULL,
                source_quote TEXT,
                difficulty TEXT CHECK(difficulty IN ('Easy','Medium','Hard')),
                question_type TEXT,
                FOREIGN KEY(chunk_id) REFERENCES chunks(chunk_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunk_rejections (
                rejection_id TEXT PRIMARY KEY,
                chunk_id TEXT NOT NULL,
                level TEXT,
                question_text TEXT,
                reason TEXT NOT NULL,
                semantic_score REAL,
                rejected_at TEXT,
                FOREIGN KEY(chunk_id) REFERENCES chunks(chunk_id)
            )
        """)

        # B01: users table now includes password_hash
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id      TEXT PRIMARY KEY,
                username     TEXT NOT NULL UNIQUE,
                email        TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at   TEXT NOT NULL
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_files (
                user_file_id TEXT PRIMARY KEY,
                user_id      TEXT NOT NULL,
                file_id      TEXT NOT NULL,
                assigned_at  TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(user_id),
                FOREIGN KEY(file_id) REFERENCES files(file_id),
                UNIQUE(user_id, file_id)
            )
        """)
        # Files whose Chroma embeddings could not be removed. Their DB rows are kept
        # until the embeddings are gone, then removed by a retry.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS pending_deletions (
                file_id    TEXT PRIMARY KEY,
                attempts   INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                updated_at TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS session_results (
                session_id TEXT PRIMARY KEY,
                user_id TEXT,
                start_time TEXT,
                end_time TEXT,
                questions_attempted INTEGER,
                average_score REAL,
                final_difficulty TEXT,
                history_json TEXT,
                FOREIGN KEY(user_id) REFERENCES users(user_id)
            )
        """)

        cur.execute("CREATE INDEX IF NOT EXISTS idx_session_results_user ON session_results(user_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_file      ON chunks(file_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_use       ON chunks(should_use);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_enrich_chunk     ON chunk_enrichments(chunk_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_questions_chunk  ON chunk_questions(chunk_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rejections_chunk ON chunk_rejections(chunk_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rejections_reason ON chunk_rejections(reason);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_user_files_user  ON user_files(user_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_user_files_file  ON user_files(file_id);")

        # Safe migrations
        for migration in [
            "ALTER TABLE chunks ADD COLUMN parent_section TEXT",
            "ALTER TABLE chunks ADD COLUMN top_header TEXT",
            "ALTER TABLE chunk_questions ADD COLUMN source_quote TEXT",
            "ALTER TABLE chunk_rejections ADD COLUMN answer_text TEXT",
            # B01: add password_hash to existing DBs that pre-date this fix
            "ALTER TABLE users ADD COLUMN password_hash TEXT NOT NULL DEFAULT ''",
            # 2.2: hash of the uploaded bytes, for exact-duplicate detection per user
            "ALTER TABLE files ADD COLUMN sha256 TEXT",
        ]:
            try:
                cur.execute(migration)
                db.logger.info(f"Migration applied: {migration}")
            except sqlite3.OperationalError:
                pass  # column already exists

        cur.execute("CREATE INDEX IF NOT EXISTS idx_files_sha256 ON files(sha256);")

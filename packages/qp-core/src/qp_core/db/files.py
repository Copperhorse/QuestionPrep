"""Files, per-user file assignment, duplicate lookups, deletion bookkeeping."""

from pathlib import Path
from typing import Any
import pandas as pd
from qp_core.db.base import Database


class FileStore(Database):
    def get_all_simhashes(self) -> dict[str, str]:
        sql = "SELECT simhash, file_id FROM files WHERE simhash IS NOT NULL"
        try:
            with self._connection() as con:
                rows = con.execute(sql).fetchall()
                return {row["simhash"]: row["file_id"] for row in rows}
        except Exception as e:
            self.logger.error(f"Failed to fetch simhashes: {e}")
            return {}

    def get_simhashes_for_user(self, user_id: str) -> dict[str, str]:
        """{simhash: file_id} for the files assigned to one user (per-user duplicate scope)."""
        sql = """
            SELECT f.simhash, f.file_id
            FROM files f
            JOIN user_files uf ON uf.file_id = f.file_id
            WHERE uf.user_id = ? AND f.simhash IS NOT NULL
        """
        try:
            with self._connection() as con:
                rows = con.execute(sql, (user_id,)).fetchall()
                return {row["simhash"]: row["file_id"] for row in rows}
        except Exception as e:
            self.logger.error(f"Failed to fetch simhashes for user: {e}")
            return {}

    def get_file_by_sha256_for_user(self, user_id: str, sha256: str) -> dict[str, Any] | None:
        """The user's existing file with exactly these bytes, if any."""
        sql = """
            SELECT f.file_id, f.file_name
            FROM files f
            JOIN user_files uf ON uf.file_id = f.file_id
            WHERE uf.user_id = ? AND f.sha256 = ?
            ORDER BY f.processed_at
            LIMIT 1
        """
        with self._connection() as con:
            row = con.execute(sql, (user_id, sha256)).fetchone()
        return dict(row) if row else None

    def get_file_name(self, file_id: str) -> str | None:
        with self._connection() as con:
            row = con.execute("SELECT file_name FROM files WHERE file_id = ?", (file_id,)).fetchone()
        return row["file_name"] if row else None

    def assign_file_to_user(self, user_id: str, file_id: str) -> bool:
        user_file_id = self._id_gen.generate_file_id()
        now = pd.Timestamp.now().isoformat()
        try:
            with self._connection() as con:
                con.execute(
                    """
                    INSERT OR IGNORE INTO user_files
                        (user_file_id, user_id, file_id, assigned_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (user_file_id, user_id, file_id, now),
                )
            self.logger.info(f"Assigned file {file_id[:8]} → user {user_id[:8]}")
            return True
        except Exception as e:
            self.logger.error(f"assign_file_to_user failed: {e}")
            return False

    def get_all_files(self) -> list[dict[str, Any]]:
        try:
            with self._connection() as con:
                rows = con.execute("SELECT * FROM files ORDER BY processed_at DESC").fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            self.logger.error(f"get_all_files failed: {e}")
            return []

    def record_pending_deletion(self, file_id: str, error: str) -> int:
        """Note that `file_id` could not be fully deleted. Returns the attempt count so far."""
        now = pd.Timestamp.now().isoformat()
        with self._connection() as con:
            con.execute(
                """
                INSERT INTO pending_deletions (file_id, attempts, last_error, updated_at)
                VALUES (?, 1, ?, ?)
                ON CONFLICT(file_id) DO UPDATE SET
                    attempts = attempts + 1, last_error = excluded.last_error,
                    updated_at = excluded.updated_at
                """,
                (file_id, str(error)[:500], now),
            )
            return con.execute("SELECT attempts FROM pending_deletions WHERE file_id = ?", (file_id,)).fetchone()[
                "attempts"
            ]

    def list_pending_deletions(self) -> list[dict[str, Any]]:
        with self._connection() as con:
            rows = con.execute(
                "SELECT file_id, attempts, last_error, updated_at FROM pending_deletions ORDER BY updated_at"
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_pending_deletion(self, file_id: str) -> None:
        with self._connection() as con:
            con.execute("DELETE FROM pending_deletions WHERE file_id = ?", (file_id,))

    def delete_file(self, file_id: str) -> bool:
        """
        Delete a file and all its cascaded data.
        Note: Chroma vector cleanup is the caller's responsibility
        (call VectorIndexer.delete_embeddings_for_file BEFORE this method).
        """
        try:
            with self._connection() as con:
                con.execute("DELETE FROM user_files WHERE file_id = ?", (file_id,))
                con.execute("DELETE FROM pending_deletions WHERE file_id = ?", (file_id,))

                chunk_rows = con.execute("SELECT chunk_id FROM chunks WHERE file_id = ?", (file_id,)).fetchall()
                chunk_ids = [row["chunk_id"] for row in chunk_rows]

                if chunk_ids:
                    for i in range(0, len(chunk_ids), 900):
                        batch = chunk_ids[i : i + 900]
                        placeholders = ",".join("?" * len(batch))
                        con.execute(
                            f"DELETE FROM chunk_enrichments WHERE chunk_id IN ({placeholders})",
                            batch,
                        )
                        con.execute(
                            f"DELETE FROM chunk_questions WHERE chunk_id IN ({placeholders})",
                            batch,
                        )
                        con.execute(
                            f"DELETE FROM chunk_rejections WHERE chunk_id IN ({placeholders})",
                            batch,
                        )

                con.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
                cur = con.execute("DELETE FROM files WHERE file_id = ?", (file_id,))

                deleted = cur.rowcount > 0
                if deleted:
                    self.logger.info(f"Successfully deleted file {file_id} and all related data.")
                return deleted
        except Exception as e:
            self.logger.error(f"Failed to delete file {file_id}: {e}")
            return False

    def delete_all_files(self) -> bool:
        try:
            with self._connection() as con:
                con.execute("DELETE FROM user_files")
                con.execute("DELETE FROM pending_deletions")
                con.execute("DELETE FROM chunk_enrichments")
                con.execute("DELETE FROM chunk_questions")
                con.execute("DELETE FROM chunk_rejections")
                con.execute("DELETE FROM chunks")
                con.execute("DELETE FROM files")
            self.logger.warning("All files wiped.")
            return True
        except Exception as e:
            self.logger.error(f"Failed to delete all files: {e}")
            return False

    def remove_file_from_user(self, user_id: str, file_id: str) -> bool:
        try:
            with self._connection() as con:
                cur = con.execute(
                    "DELETE FROM user_files WHERE user_id = ? AND file_id = ?",
                    (user_id, file_id),
                )
            removed = cur.rowcount > 0
            if removed:
                self.logger.info(f"Removed file {file_id[:8]} from user {user_id[:8]}")
            return removed
        except Exception as e:
            self.logger.error(f"remove_file_from_user failed: {e}")
            return False

    def get_files_for_user(self, user_id: str) -> list[dict[str, Any]]:
        sql = """
            SELECT f.*, uf.assigned_at
            FROM user_files uf
            JOIN files f ON uf.file_id = f.file_id
            WHERE uf.user_id = ?
            ORDER BY uf.assigned_at DESC
        """
        try:
            with self._connection() as con:
                rows = con.execute(sql, (user_id,)).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            self.logger.error(f"get_files_for_user failed: {e}")
            return []

    def get_users_for_file(self, file_id: str) -> list[dict[str, Any]]:
        sql = """
            SELECT u.user_id, u.username, u.email, u.created_at, uf.assigned_at
            FROM user_files uf
            JOIN users u ON uf.user_id = u.user_id
            WHERE uf.file_id = ?
            ORDER BY uf.assigned_at DESC
        """
        try:
            with self._connection() as con:
                rows = con.execute(sql, (file_id,)).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            self.logger.error(f"get_users_for_file failed: {e}")
            return []

    def save_file_metadata(self, file_id, file_path, simhash, metadata, content_length, sha256=None) -> bool:
        data = {
            "file_id": file_id,
            "file_path": str(file_path),
            "file_name": Path(file_path).name,
            "simhash": simhash,
            "format": metadata.get("format", ""),
            "title": metadata.get("title", ""),
            "author": metadata.get("author", ""),
            "creation_date": metadata.get("creationDate", ""),
            "processed_at": pd.Timestamp.now().isoformat(),
            "content_length": content_length,
            "sha256": sha256,
        }
        try:
            with self._connection() as con:
                cols = ", ".join(data.keys())
                vals = ", ".join("?" * len(data))
                con.execute(
                    f"INSERT OR REPLACE INTO files ({cols}) VALUES ({vals})",
                    list(data.values()),
                )
            return True
        except Exception as e:
            self.logger.error(f"Metadata save failed: {e}")
            return False

    def get_pending_files(self, limit: int = 10, exclude: list[str] | None = None) -> list[str]:
        """
        Files that still have at least one usable chunk nobody has attempted yet.

        A chunk counts as attempted once it has a question, an enrichment row,
        or a rejection row. (Previously only questions counted, so any chunk that
        produced no accepted question stayed "pending" forever.)
        """
        exclude = list(exclude or [])
        not_in = ""
        params: list[Any] = []
        if exclude:
            not_in = f"AND c.file_id NOT IN ({','.join('?' * len(exclude))})"
            params.extend(exclude)
        sql = f"""
            SELECT DISTINCT c.file_id
            FROM chunks c
            WHERE c.should_use = 1
              {not_in}
              AND NOT EXISTS (SELECT 1 FROM chunk_questions q WHERE q.chunk_id = c.chunk_id)
              AND NOT EXISTS (SELECT 1 FROM chunk_enrichments e WHERE e.chunk_id = c.chunk_id)
              AND NOT EXISTS (SELECT 1 FROM chunk_rejections r WHERE r.chunk_id = c.chunk_id)
            LIMIT ?
        """
        params.append(limit)
        with self._connection() as con:
            rows = con.execute(sql, params).fetchall()
        return [r["file_id"] for r in rows]

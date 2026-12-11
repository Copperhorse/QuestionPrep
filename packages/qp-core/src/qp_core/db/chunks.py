"""Chunks, rejections, enrichment and generated questions."""

import json
from typing import Any
import pandas as pd
from qp_core.db.base import Database


class ChunkStore(Database):
    def get_chunk_ids_for_file(self, file_id: str) -> list[str]:
        """
        B12: Helper used by Embedder.delete_embeddings_for_file so Chroma
        can delete question vectors associated with this file's chunks.
        """
        try:
            with self._connection() as con:
                rows = con.execute("SELECT chunk_id FROM chunks WHERE file_id = ?", (file_id,)).fetchall()
            return [r["chunk_id"] for r in rows]
        except Exception as e:
            self.logger.error(f"get_chunk_ids_for_file failed: {e}")
            return []

    def save_chunks(self, file_id: str, chunks: list[dict[str, Any]]) -> bool:
        if not chunks:
            return False
        rows = []
        for chunk in chunks:
            eval_data = chunk.get("evaluation", {})
            meta = chunk.get("metadata", {})
            rows.append(
                (
                    chunk["chunk_id"],
                    file_id,
                    chunk["chunk_index"],
                    chunk["content"],
                    meta.get("content_type", "text"),
                    chunk.get("estimated_tokens", 0),
                    meta.get("section_header", ""),
                    meta.get("parent_section", ""),
                    meta.get("top_header", ""),
                    chunk.get("prev_chunk_id"),
                    chunk.get("next_chunk_id"),
                    eval_data.get("quality_score", 0.0),
                    1 if eval_data.get("should_use", True) else 0,
                )
            )
        try:
            with self._connection() as con:
                con.executemany(
                    """
                    INSERT OR REPLACE INTO chunks
                    (chunk_id, file_id, chunk_index, content, content_type,
                     estimated_tokens, section_header, parent_section, top_header,
                     prev_chunk_id, next_chunk_id, quality_score, should_use)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            return True
        except Exception as e:
            self.logger.error(f"Failed to save chunks: {e}")
            return False

    def get_chunks_for_file_ordered(self, file_id: str) -> list[dict[str, Any]]:
        sql = """
            SELECT c.*,
                e.summary AS existing_summary,
                e.tags AS existing_tags
            FROM chunks c
            LEFT JOIN chunk_enrichments e ON c.chunk_id = e.chunk_id
            LEFT JOIN chunk_questions q ON c.chunk_id = q.chunk_id
            WHERE c.file_id = ?
            AND c.should_use = 1
            AND q.question_id IS NULL
            ORDER BY c.chunk_index
        """
        with self._connection() as con:
            return [dict(r) for r in con.execute(sql, (file_id,)).fetchall()]

    def save_rejections(self, chunk_id: str, rejections: list[dict[str, Any]]) -> None:
        if not rejections:
            return
        rows = []
        now = pd.Timestamp.now().isoformat()
        for idx, rej in enumerate(rejections):
            rejection_id = f"{chunk_id}_rej{idx + 1}"
            rows.append(
                (
                    rejection_id,
                    chunk_id,
                    rej.get("level"),
                    rej.get("question", "")[:500],
                    rej.get("answer", rej.get("answer_text", ""))[:1000],
                    rej.get("reason", "Unknown"),
                    rej.get("semantic_score"),
                    now,
                )
            )
        try:
            with self._connection() as con:
                con.executemany(
                    """
                    INSERT OR REPLACE INTO chunk_rejections
                    (rejection_id, chunk_id, level, question_text, answer_text,
                     reason, semantic_score, rejected_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        except Exception as e:
            self.logger.error(f"Failed to save rejections for {chunk_id}: {e}")

    def get_rejections_for_file(self, file_id: str) -> list[dict[str, Any]]:
        sql = """
            SELECT r.rejection_id, r.chunk_id, r.level, r.question_text,
                   r.reason, r.semantic_score, r.rejected_at
            FROM chunk_rejections r
            JOIN chunks c ON r.chunk_id = c.chunk_id
            WHERE c.file_id = ?
            ORDER BY r.rejected_at DESC
        """
        try:
            with self._connection() as con:
                rows = con.execute(sql, (file_id,)).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            self.logger.error(f"get_rejections_for_file failed: {e}")
            return []

    def save_enrichment(self, chunk_id: str, data: dict[str, Any]) -> None:
        try:
            tags = json.dumps(data.get("tags", []))
            triplets = json.dumps(data.get("triplets", []))
        except Exception:
            return
        with self._connection() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO chunk_enrichments
                (chunk_id, tags, triplets, summary, processed_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    chunk_id,
                    tags,
                    triplets,
                    data.get("summary", ""),
                    pd.Timestamp.now().isoformat(),
                ),
            )

    def delete_enrichment(self, chunk_id: str) -> None:
        """Forget a chunk's enrichment so it counts as not yet attempted."""
        with self._connection() as con:
            con.execute("DELETE FROM chunk_enrichments WHERE chunk_id = ?", (chunk_id,))

    def get_questions_for_chunk(self, chunk_id: str) -> list[dict[str, Any]]:
        sql = """
            SELECT q.question_id, q.chunk_id, q.question_text, q.answer_text,
                   q.source_quote, q.difficulty, q.question_type, e.tags
            FROM chunk_questions q
            LEFT JOIN chunk_enrichments e ON q.chunk_id = e.chunk_id
            WHERE q.chunk_id = ?
        """
        try:
            with self._connection() as con:
                rows = con.execute(sql, (chunk_id,)).fetchall()
            result = []
            for r in rows:
                row = dict(r)
                try:
                    row["tags"] = json.loads(row["tags"] or "[]")
                except (TypeError, json.JSONDecodeError):
                    row["tags"] = []
                result.append(row)
            return result
        except Exception as e:
            self.logger.error(f"get_questions_for_chunk failed: {e}")
            return []

    def get_questions_for_file(self, file_id: str) -> list[dict[str, Any]]:
        sql = """
            SELECT q.question_id, q.chunk_id, c.file_id, q.question_text, q.answer_text,
                   q.source_quote, q.difficulty, q.question_type, e.tags
            FROM chunk_questions q
            JOIN chunks c ON q.chunk_id = c.chunk_id
            LEFT JOIN chunk_enrichments e ON q.chunk_id = e.chunk_id
            WHERE c.file_id = ?
            ORDER BY c.chunk_index
        """
        try:
            with self._connection() as con:
                rows = con.execute(sql, (file_id,)).fetchall()
            result = []
            for r in rows:
                row = dict(r)
                try:
                    row["tags"] = json.loads(row["tags"] or "[]")
                except (TypeError, json.JSONDecodeError):
                    row["tags"] = []
                result.append(row)
            return result
        except Exception as e:
            self.logger.error(f"get_questions_for_file failed: {e}")
            return []

    def get_questions_for_user(self, user_id: str) -> list[dict[str, Any]]:
        sql = """
            SELECT
                q.question_id, q.chunk_id, q.question_text, q.answer_text,
                q.source_quote, q.difficulty, q.question_type, e.tags
            FROM chunk_questions q
            JOIN chunks c       ON q.chunk_id  = c.chunk_id
            JOIN user_files uf  ON c.file_id   = uf.file_id
            LEFT JOIN chunk_enrichments e ON q.chunk_id = e.chunk_id
            WHERE uf.user_id = ?
            ORDER BY uf.assigned_at DESC, c.chunk_index
        """
        try:
            with self._connection() as con:
                rows = con.execute(sql, (user_id,)).fetchall()
            result = []
            for r in rows:
                row = dict(r)
                try:
                    row["tags"] = json.loads(row["tags"] or "[]")
                except (TypeError, json.JSONDecodeError):
                    row["tags"] = []
                result.append(row)
            return result
        except Exception as e:
            self.logger.error(f"get_questions_for_user failed: {e}")
            return []

    def save_questions(self, chunk_id: str, qa_pairs: list[dict[str, Any]]) -> None:
        if not qa_pairs:
            return
        rows = []
        for idx, qa in enumerate(qa_pairs):
            q_id = f"{chunk_id}_q{idx + 1}"
            q_text = qa.get("question_text", qa.get("question", "")).strip()
            a_text = qa.get("answer_text", qa.get("answer", "")).strip()
            q_type = qa.get("question_type", qa.get("type", "Fact")).capitalize()
            source_quote = qa.get("source_quote", "").strip()
            rows.append(
                (
                    q_id,
                    chunk_id,
                    q_text,
                    a_text,
                    source_quote,
                    qa.get("difficulty", "Medium"),
                    q_type,
                )
            )
        with self._connection() as con:
            con.executemany(
                """
                INSERT OR REPLACE INTO chunk_questions
                (question_id, chunk_id, question_text, answer_text,
                 source_quote, difficulty, question_type)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def get_all_enriched_file_ids(self) -> list[str]:
        sql = """
            SELECT DISTINCT c.file_id
            FROM chunk_questions q
            JOIN chunks c ON q.chunk_id = c.chunk_id
        """
        try:
            with self._connection() as con:
                rows = con.execute(sql).fetchall()
            return [r["file_id"] for r in rows]
        except Exception as e:
            self.logger.error(f"get_all_enriched_file_ids failed: {e}")
            return []

"""Persisted interview session results."""

import json
from typing import Any
from qp_core.db.base import Database


class ResultStore(Database):
    def save_session_result(
        self,
        session_id: str,
        user_id: str | None,
        start_time: str,
        end_time: str,
        questions_attempted: int,
        average_score: float,
        final_difficulty: str,
        history_json: str,
    ) -> bool:
        sql = """
            INSERT OR REPLACE INTO session_results
            (session_id, user_id, start_time, end_time, questions_attempted,
                average_score, final_difficulty, history_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        try:
            with self._connection() as con:
                con.execute(
                    sql,
                    (
                        session_id,
                        user_id,
                        start_time,
                        end_time,
                        questions_attempted,
                        average_score,
                        final_difficulty,
                        history_json,
                    ),
                )
            self.logger.info(f"Saved session result for session: {session_id}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to save session result {session_id}: {e}")
            return False

    def get_session_result(self, session_id: str) -> dict[str, Any] | None:
        sql = "SELECT * FROM session_results WHERE session_id = ?"
        try:
            with self._connection() as con:
                row = con.execute(sql, (session_id,)).fetchone()
            if row:
                result = dict(row)
                result["history"] = json.loads(result["history_json"]) if result["history_json"] else []
                del result["history_json"]
                return result
            return None
        except Exception as e:
            self.logger.error(f"Failed to get session result {session_id}: {e}")
            return None

    def get_session_results_for_user(self, user_id: str) -> list[dict[str, Any]]:
        sql = "SELECT * FROM session_results WHERE user_id = ? ORDER BY end_time DESC"
        try:
            with self._connection() as con:
                rows = con.execute(sql, (user_id,)).fetchall()
            results = []
            for r in rows:
                result = dict(r)
                result["history"] = json.loads(result["history_json"]) if result["history_json"] else []
                del result["history_json"]
                results.append(result)
            return results
        except Exception as e:
            self.logger.error(f"Failed to fetch session results for user {user_id}: {e}")
            return []

    def list_session_summaries(self, user_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """A user's stored sessions, newest first, without the (large) per-question history."""
        sql = """
            SELECT session_id, start_time, end_time, questions_attempted,
                   average_score, final_difficulty
            FROM session_results
            WHERE user_id = ?
            ORDER BY end_time DESC
            LIMIT ?
        """
        try:
            with self._connection() as con:
                rows = con.execute(sql, (user_id, limit)).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            self.logger.error(f"Failed to list sessions for user {user_id}: {e}")
            return []

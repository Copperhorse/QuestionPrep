"""Accounts: password hashing, lookup, e-mail changes."""

import hashlib
import secrets
import sqlite3
from typing import Any
import pandas as pd
from qp_core.db.base import Database


class UserStore(Database):
    @staticmethod
    def _hash_password(password: str) -> str:
        salt = secrets.token_hex(16)
        pw_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations=260_000,
        ).hex()
        return f"{salt}:{pw_hash}"

    @staticmethod
    def _verify_hash(password: str, stored: str) -> bool:
        try:
            salt, expected = stored.split(":", 1)
        except ValueError:
            return False
        actual = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations=260_000,
        ).hex()
        return secrets.compare_digest(actual, expected)

    @staticmethod
    def normalize_email(email: str) -> str:
        """Emails are the login identifier, so store and compare them trimmed and lower-case."""
        return (email or "").strip().lower()

    def _email_taken(self, con, email: str, except_user_id: str | None = None) -> bool:
        # LOWER() also catches legacy rows that were stored with capitals.
        row = con.execute("SELECT user_id FROM users WHERE LOWER(email) = ?", (email,)).fetchone()
        return bool(row) and row["user_id"] != except_user_id

    def create_user(self, username: str, email: str, password: str) -> str | None:
        """
        B01: Create a new user. The plaintext password is hashed before storage.
        The email (normalised to lower-case) is the login identifier and must be unique.
        Returns user_id on success, None on duplicate username/email.
        """
        email = self.normalize_email(email)
        user_id = self._id_gen.generate_file_id()
        now = pd.Timestamp.now().isoformat()
        pw_hash = self._hash_password(password)
        try:
            with self._connection() as con:
                if self._email_taken(con, email):
                    self.logger.error(f"Failed to create user '{username}': email already exists")
                    return None
                con.execute(
                    """
                    INSERT INTO users (user_id, username, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (user_id, username, email, pw_hash, now),
                )
            self.logger.info(f"Created user '{username}' → {user_id[:8]}")
            return user_id
        except sqlite3.IntegrityError:
            self.logger.error(f"Failed to create user '{username}' — username or email already exists")
            return None
        except Exception as e:
            self.logger.error(f"create_user failed: {e}")
            return None

    def verify_password(self, email: str, password: str) -> bool:
        """
        B01: Verify a login attempt by email + password. Returns True if it matches.
        Uses constant-time comparison to prevent timing attacks.
        """
        try:
            with self._connection() as con:
                row = con.execute(
                    "SELECT password_hash FROM users WHERE LOWER(email) = ?",
                    (self.normalize_email(email),),
                ).fetchone()
            if not row or not row["password_hash"]:
                return False
            return self._verify_hash(password, row["password_hash"])
        except Exception as e:
            self.logger.error(f"verify_password failed: {e}")
            return False

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        """Returns user record WITHOUT password_hash for safety."""
        try:
            with self._connection() as con:
                row = con.execute(
                    "SELECT user_id, username, email, created_at FROM users WHERE LOWER(email) = ?",
                    (self.normalize_email(email),),
                ).fetchone()
            return dict(row) if row else None
        except Exception as e:
            self.logger.error(f"get_user_by_email failed: {e}")
            return None

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        """Returns user record WITHOUT password_hash for safety."""
        try:
            with self._connection() as con:
                row = con.execute(
                    "SELECT user_id, username, email, created_at FROM users WHERE user_id = ?",
                    (user_id,),
                ).fetchone()
            return dict(row) if row else None
        except Exception as e:
            self.logger.error(f"get_user_by_id failed: {e}")
            return None

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        """Returns user record WITHOUT password_hash for safety."""
        try:
            with self._connection() as con:
                row = con.execute(
                    "SELECT user_id, username, email, created_at FROM users WHERE username = ?",
                    (username,),
                ).fetchone()
            return dict(row) if row else None
        except Exception as e:
            self.logger.error(f"get_user_by_username failed: {e}")
            return None

    def list_users(self) -> list[dict[str, Any]]:
        try:
            with self._connection() as con:
                rows = con.execute(
                    "SELECT user_id, username, email, created_at FROM users ORDER BY created_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            self.logger.error(f"list_users failed: {e}")
            return []

    def delete_user(self, user_id: str) -> bool:
        try:
            with self._connection() as con:
                con.execute("DELETE FROM user_files WHERE user_id = ?", (user_id,))
                con.execute("DELETE FROM session_results WHERE user_id = ?", (user_id,))
                cur = con.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
                deleted = cur.rowcount > 0
                if deleted:
                    self.logger.info(f"Successfully deleted user {user_id}")
                return deleted
        except Exception as e:
            self.logger.error(f"Failed to delete user {user_id}: {e}")
            return False

    def update_user_email(self, user_id: str, new_email: str) -> bool:
        new_email = self.normalize_email(new_email)
        try:
            with self._connection() as con:
                if self._email_taken(con, new_email, except_user_id=user_id):
                    self.logger.error(f"Email {new_email} is already in use.")
                    return False
                cur = con.execute("UPDATE users SET email = ? WHERE user_id = ?", (new_email, user_id))
                return cur.rowcount > 0
        except sqlite3.IntegrityError:
            self.logger.error(f"Email {new_email} is already in use.")
            return False
        except Exception as e:
            self.logger.error(f"Failed to update user {user_id}: {e}")
            return False

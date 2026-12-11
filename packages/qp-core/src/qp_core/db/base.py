"""Connection handling shared by every store."""

import logging
import sqlite3
from contextlib import contextmanager

from qp_core.db.schema import init_schema
from qp_core.IDGenerator import IDGenerator


class Database:
    def __init__(self, db_path: str = "data/rag_staging.db", log_level=logging.INFO):
        self.db_path = db_path
        self._id_gen = IDGenerator()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(log_level)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
            self.logger.addHandler(handler)
        init_schema(self)

    @contextmanager
    def _connection(self):
        con = sqlite3.connect(self.db_path, timeout=30)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON;")
        con.execute("PRAGMA journal_mode = WAL;")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

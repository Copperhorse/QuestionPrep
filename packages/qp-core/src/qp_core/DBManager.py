"""The application's SQLite access point: one class composed from the per-concern stores in `qp_core.db`."""

from qp_core.db.chunks import ChunkStore
from qp_core.db.files import FileStore
from qp_core.db.results import ResultStore
from qp_core.db.users import UserStore


class DBManager(UserStore, ResultStore, FileStore, ChunkStore):
    """Same public API as before the split; each group of methods lives in its own module."""

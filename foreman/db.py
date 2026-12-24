import sqlite3
from .config import DB_PATH


class _ClosingConnection(sqlite3.Connection):
    """`with get_conn() as conn:` commits (or rolls back) and then CLOSES the connection.
    Plain sqlite3 only commits, so long-running processes (dashboard, monitor) leaked connections."""
    def __exit__(self, exc_type, exc, tb):
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            self.close()


def get_conn():
    # timeout: wait up to 30 s if another process (dashboard, monitor, MCP server) is writing,
    # instead of failing straight away with "database is locked".
    conn = sqlite3.connect(DB_PATH, timeout=30, factory=_ClosingConnection)
    conn.row_factory = sqlite3.Row
    return conn

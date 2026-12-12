import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "study_history.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS threads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                title TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (thread_id) REFERENCES threads(id)
            )
            """
        )


def create_thread(device_id: str, first_question: str) -> int:
    clean = " ".join(first_question.strip().split())
    title = clean[:45] + ("..." if len(clean) > 45 else "") or "Untitled Study Topic"
    now = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO threads (device_id, title, updated_at) VALUES (?, ?, ?)",
            (device_id, title, now),
        )
        return int(cursor.lastrowid)


def save_message(thread_id: int, role: str, content: str) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO messages (thread_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (thread_id, role, content, now),
        )
        conn.execute(
            "UPDATE threads SET updated_at = ? WHERE id = ?",
            (now, thread_id),
        )


def get_threads(device_id: str):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, title, updated_at FROM threads WHERE device_id = ? ORDER BY updated_at DESC",
            (device_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_messages(thread_id: int):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE thread_id = ? ORDER BY id ASC",
            (thread_id,),
        ).fetchall()
        return [dict(r) for r in rows]
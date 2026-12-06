from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
import uuid


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChatStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _initialize(self) -> None:
        with self._lock, self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_conversation_idx ON messages(conversation_id, created_at);
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)

    def create_conversation(self, title: str | None = None) -> dict:
        now, identifier = _now(), str(uuid.uuid4())
        title = (title or "New conversation").strip() or "New conversation"
        with self._lock, self._connect() as db:
            db.execute("INSERT INTO conversations VALUES (?, ?, ?, ?)", (identifier, title, now, now))
        return self.get_conversation(identifier)

    def list_conversations(self) -> list[dict]:
        with self._lock, self._connect() as db:
            rows = db.execute("SELECT * FROM conversations ORDER BY updated_at DESC").fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, identifier: str) -> dict | None:
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM conversations WHERE id=?", (identifier,)).fetchone()
            if row is None:
                return None
            result = dict(row)
            result["messages"] = [dict(message) for message in db.execute(
                "SELECT id, role, content, created_at FROM messages WHERE conversation_id=? ORDER BY created_at, rowid",
                (identifier,),
            ).fetchall()]
        return result

    def rename_conversation(self, identifier: str, title: str) -> dict | None:
        with self._lock, self._connect() as db:
            cursor = db.execute("UPDATE conversations SET title=?, updated_at=? WHERE id=?", (title.strip(), _now(), identifier))
            if cursor.rowcount == 0:
                return None
        return self.get_conversation(identifier)

    def delete_conversation(self, identifier: str) -> bool:
        with self._lock, self._connect() as db:
            cursor = db.execute("DELETE FROM conversations WHERE id=?", (identifier,))
        return cursor.rowcount > 0

    def add_message(self, identifier: str, role: str, content: str) -> dict | None:
        now, message_id = _now(), str(uuid.uuid4())
        with self._lock, self._connect() as db:
            exists = db.execute("SELECT 1 FROM conversations WHERE id=?", (identifier,)).fetchone()
            if exists is None:
                return None
            db.execute("INSERT INTO messages VALUES (?, ?, ?, ?, ?)", (message_id, identifier, role, content, now))
            db.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now, identifier))
            if role == "user":
                row = db.execute("SELECT title FROM conversations WHERE id=?", (identifier,)).fetchone()
                if row["title"] == "New conversation":
                    first_line = content.strip().splitlines()
                    if first_line:
                        db.execute("UPDATE conversations SET title=? WHERE id=?", (first_line[0][:80], identifier))
        return {"id": message_id, "role": role, "content": content, "created_at": now}

    def delete_last_assistant(self, identifier: str) -> dict | None:
        with self._lock, self._connect() as db:
            last = db.execute(
                "SELECT id, role FROM messages WHERE conversation_id=? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (identifier,),
            ).fetchone()
            if last is None or last["role"] != "assistant":
                return None
            db.execute("DELETE FROM messages WHERE id=?", (last["id"],))
            db.execute("UPDATE conversations SET updated_at=? WHERE id=?", (_now(), identifier))
        return self.get_conversation(identifier)

    def get_setting(self, key: str, default=None):
        with self._lock, self._connect() as db:
            row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return default if row is None else json.loads(row["value"])

    def set_setting(self, key: str, value) -> None:
        with self._lock, self._connect() as db:
            db.execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                       (key, json.dumps(value)))

    def prompt_for(self, identifier: str, latest_user_message: str, max_messages: int = 20) -> str:
        conversation = self.get_conversation(identifier)
        if conversation is None:
            raise KeyError(identifier)
        entries = conversation["messages"][-max_messages:]
        lines = ["<|system|>\nYou are SHIFT-1-Flash. Answer accurately and say when you do not know."]
        for message in entries:
            lines.append(f"<|{message['role']}|>\n{message['content']}")
        lines.append(f"<|user|>\n{latest_user_message}\n<|assistant|>\n")
        return "\n".join(lines)

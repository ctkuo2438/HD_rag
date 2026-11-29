"""Local SQLite history: conversations, their answers and validated charts, per browser owner.

Images are never stored. A chart is kept as its validated extraction result, keyed
by the image's SHA-256 digest, so a later question or a new conversation about the
same image can reuse it without another Vision call. Every read and write is scoped
to an owner ID that only this store issues.
"""

from __future__ import annotations

import json
import re
import secrets
import sqlite3
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from human_design.vision.models import BodyGraphExtractionResult, bodygraph_result_from_dict

SCHEMA_VERSION = 1
TITLE_CHARACTERS = 80
_SCHEMA = """
CREATE TABLE owners (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL
);
CREATE TABLE charts (
    owner_id TEXT NOT NULL REFERENCES owners(id) ON DELETE CASCADE,
    digest TEXT NOT NULL,
    chart_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (owner_id, digest)
);
CREATE TABLE conversations (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL REFERENCES owners(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    chart_digest TEXT,
    chart_name TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX conversations_by_owner ON conversations(owner_id, updated_at);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    chart_name TEXT,
    answer_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX messages_by_conversation ON messages(conversation_id, id);
"""


class ConversationStoreError(RuntimeError):
    """Safe storage error; never includes stored questions, answers or chart data."""


class UnknownConversationError(LookupError):
    """The conversation does not exist or belongs to another owner."""


@dataclass(frozen=True)
class Conversation:
    id: str
    title: str
    chart_name: str | None
    updated_at: float
    chart_digest: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Message:
    question: str
    chart_name: str | None
    answer: dict[str, Any]
    created_at: float


@dataclass(frozen=True)
class ChartRef:
    """The chart a question attached: its content digest and a display name."""

    digest: str
    name: str


def conversation_title(question: str) -> str:
    """The first words of the first question, on one line."""
    title = re.sub(r"\s+", " ", question).strip()
    return title if len(title) <= TITLE_CHARACTERS else title[: TITLE_CHARACTERS - 1].rstrip() + "…"


class ConversationStore:
    """Conversations in one SQLite file, created owner-readable only (mode 0600)."""

    def __init__(self, path: Path, *, clock: Callable[[], float] = time.time) -> None:
        self._path = path
        self._clock = clock
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600, exist_ok=True)
        with self._connect() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.executescript(_SCHEMA + f"PRAGMA user_version = {SCHEMA_VERSION};")
            elif version != SCHEMA_VERSION:
                raise ConversationStoreError(f"Unsupported conversation database version {version}")

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        db = sqlite3.connect(self._path, timeout=10)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:  # commit, or roll back on error
                yield db
        finally:
            db.close()

    def new_owner(self) -> str:
        owner_id = secrets.token_urlsafe(32)
        with self._connect() as db:
            db.execute("INSERT INTO owners (id, created_at) VALUES (?, ?)", (owner_id, self._clock()))
        return owner_id

    def has_owner(self, owner_id: str) -> bool:
        with self._connect() as db:
            return db.execute("SELECT 1 FROM owners WHERE id = ?", (owner_id,)).fetchone() is not None

    def conversations(self, owner_id: str) -> tuple[Conversation, ...]:
        """The owner's conversations, most recently updated first."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT id, title, chart_name, updated_at, chart_digest FROM conversations "
                "WHERE owner_id = ? ORDER BY updated_at DESC, rowid DESC",
                (owner_id,),
            ).fetchall()
        return tuple(Conversation(*row) for row in rows)

    def conversation(self, owner_id: str, conversation_id: str) -> Conversation | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT id, title, chart_name, updated_at, chart_digest FROM conversations WHERE owner_id = ? AND id = ?",
                (owner_id, conversation_id),
            ).fetchone()
        return None if row is None else Conversation(*row)

    def messages(self, owner_id: str, conversation_id: str) -> tuple[Message, ...]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT m.question, m.chart_name, m.answer_json, m.created_at FROM messages m "
                "JOIN conversations c ON c.id = m.conversation_id "
                "WHERE c.owner_id = ? AND c.id = ? ORDER BY m.id",
                (owner_id, conversation_id),
            ).fetchall()
        return tuple(Message(question, name, json.loads(answer), created) for question, name, answer, created in rows)

    def chart(self, owner_id: str, digest: str) -> BodyGraphExtractionResult | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT chart_json FROM charts WHERE owner_id = ? AND digest = ?", (owner_id, digest)
            ).fetchone()
        if row is None:
            return None
        try:
            return bodygraph_result_from_dict(json.loads(row[0]))
        except (ValueError, TypeError, KeyError):
            raise ConversationStoreError("The saved chart could not be loaded; upload the chart again") from None

    def save_chart(self, owner_id: str, digest: str, chart: BodyGraphExtractionResult) -> None:
        if not chart.validation_result.is_valid:
            raise ValueError("Only validated charts are saved")
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO charts (owner_id, digest, chart_json, created_at) VALUES (?, ?, ?, ?)",
                (owner_id, digest, json.dumps(asdict(chart), separators=(",", ":")), self._clock()),
            )

    def add_message(
        self,
        owner_id: str,
        conversation_id: str | None,
        question: str,
        answer: Mapping[str, Any],
        *,
        chart: ChartRef | None = None,
    ) -> Conversation:
        """Append an answered question, creating the conversation when no ID is given.

        A question that attached a chart makes it the conversation's chart.
        """
        now = self._clock()
        answer_json = json.dumps(dict(answer), separators=(",", ":"))
        with self._connect() as db:
            if conversation_id is None:
                conversation_id = secrets.token_urlsafe(16)
                db.execute(
                    "INSERT INTO conversations (id, owner_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (conversation_id, owner_id, conversation_title(question), now, now),
                )
            elif (
                db.execute(
                    "SELECT 1 FROM conversations WHERE owner_id = ? AND id = ?", (owner_id, conversation_id)
                ).fetchone()
                is None
            ):
                raise UnknownConversationError("Unknown conversation")
            if chart is not None:
                db.execute(
                    "UPDATE conversations SET chart_digest = ?, chart_name = ? WHERE id = ?",
                    (chart.digest, chart.name, conversation_id),
                )
            db.execute(
                "INSERT INTO messages (conversation_id, question, chart_name, answer_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (conversation_id, question, None if chart is None else chart.name, answer_json, now),
            )
            db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        conversation = self.conversation(owner_id, conversation_id)
        assert conversation is not None
        return conversation

    def delete_conversation(self, owner_id: str, conversation_id: str) -> bool:
        """Delete a conversation, its messages, and the owner's charts no conversation still uses."""
        with self._connect() as db:
            deleted = db.execute(
                "DELETE FROM conversations WHERE owner_id = ? AND id = ?", (owner_id, conversation_id)
            ).rowcount
            if deleted:
                db.execute(
                    "DELETE FROM charts WHERE owner_id = ? AND digest NOT IN "
                    "(SELECT chart_digest FROM conversations WHERE owner_id = ? AND chart_digest IS NOT NULL)",
                    (owner_id, owner_id),
                )
        return bool(deleted)

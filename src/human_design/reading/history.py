"""Context management for follow-up questions: which earlier turns the model sees.

Only the newest turns that fit a fixed budget are kept, so a long conversation never
grows the prompt without bound. Earlier answers lose their citation markers: source
IDs are renumbered for every answer, so an old [S1] would point at a different
passage, and only the current answer's sources may be cited.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from human_design.reading.models import ConversationTurn

MAX_TURNS = 6
MAX_CHARACTERS = 6000
MAX_ANSWER_CHARACTERS = 1200
_CITATIONS = re.compile(r"[ \t]*\[S\d+(?:\s*[,;]\s*S\d+)*\]")


def recent_history(turns: Sequence[ConversationTurn]) -> tuple[ConversationTurn, ...]:
    """The newest turns within the budget, oldest first; the latest turn is always kept."""
    kept: list[ConversationTurn] = []
    used = 0
    for turn in reversed(turns[-MAX_TURNS:]):
        answer = _CITATIONS.sub("", turn.answer).strip()
        if len(answer) > MAX_ANSWER_CHARACTERS:
            answer = answer[: MAX_ANSWER_CHARACTERS - 1].rstrip() + "…"
        size = len(turn.question) + len(answer)
        if kept and used + size > MAX_CHARACTERS:
            break
        kept.append(ConversationTurn(turn.question, answer))
        used += size
    return tuple(reversed(kept))

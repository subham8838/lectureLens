"""Spaced revision reminders.

Stored as JSON at config.ROOT / "reminders.json" — outside the repo, next
to transcripts/ and the local Qdrant folder, so a fresh clone keeps working
and reminders survive a re-install of the code.

Each reminder:
    id          uuid4 string
    title       e.g. "Revise DSA-Notes.pdf (day 1)"
    file_name   the PDF the reminder is about ("" for a general reminder)
    kind        "revise" or "quiz"
    due_date    "YYYY-MM-DD"
    created_date "YYYY-MM-DD"
    done        bool

Default schedule is spaced repetition: +1, +3 and +7 days after ingesting
a PDF. A low quiz score (< 60%) adds a "revise tomorrow" reminder.
"""

import json
import uuid
from datetime import date, timedelta
from pathlib import Path

from ytrag.config import ROOT

REMINDERS_FILE = ROOT / "reminders.json"


def _load() -> list[dict]:
    if not REMINDERS_FILE.exists():
        return []
    try:
        data = json.loads(REMINDERS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save(reminders: list[dict]) -> None:
    REMINDERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    REMINDERS_FILE.write_text(
        json.dumps(reminders, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _today() -> date:
    return date.today()


def add_reminder(title: str, file_name: str = "", kind: str = "revise",
                 due_date: str | None = None) -> dict:
    """Add one reminder. due_date defaults to today, format YYYY-MM-DD."""
    reminders = _load()
    reminder = {
        "id": str(uuid.uuid4()),
        "title": title,
        "file_name": file_name,
        "kind": kind,
        "due_date": due_date or _today().isoformat(),
        "created_date": _today().isoformat(),
        "done": False,
    }
    reminders.append(reminder)
    _save(reminders)
    return reminder


def add_reminders_for_pdf(file_name: str, title: str | None = None) -> list[dict]:
    """Spaced revision reminders for a newly ingested PDF: +1, +3, +7 days.

    Skips creating duplicates if the same file already has undone reminders
    due on those dates.
    """
    base = title or file_name
    existing = _load()
    created: list[dict] = []
    for days, label in ((1, "day 1"), (3, "day 3"), (7, "day 7")):
        due = (_today() + timedelta(days=days)).isoformat()
        duplicate = any(
            r.get("file_name") == file_name
            and r.get("due_date") == due
            and not r.get("done")
            for r in existing
        )
        if duplicate:
            continue
        created.append(
            add_reminder(
                title=f"Revise {base} ({label})",
                file_name=file_name,
                kind="revise",
                due_date=due,
            )
        )
        existing = _load()
    return created


def add_revise_tomorrow(file_name: str, title: str | None = None) -> dict | None:
    """Add a 'revise tomorrow' reminder, unless one is already due for it.

    Used after a low quiz score. Returns the new reminder, or None if one
    already exists undone for that file due tomorrow or earlier.
    """
    tomorrow = (_today() + timedelta(days=1)).isoformat()
    for r in _load():
        if (
            r.get("file_name") == file_name
            and not r.get("done")
            and r.get("due_date", "") <= tomorrow
        ):
            return None
    return add_reminder(
        title=f"Revise {title or file_name} — quiz score was low",
        file_name=file_name,
        kind="revise",
        due_date=tomorrow,
    )


def list_reminders(due_only: bool = False) -> list[dict]:
    """All reminders, soonest due first. due_only=True keeps only overdue /
    due-today undone ones."""
    reminders = sorted(_load(), key=lambda r: (r.get("due_date", ""), r.get("created_date", "")))
    if due_only:
        today = _today().isoformat()
        return [r for r in reminders if not r.get("done") and r.get("due_date", "") <= today]
    return reminders


def list_due() -> list[dict]:
    """Undone reminders due today or earlier."""
    return list_reminders(due_only=True)


def mark_done(reminder_id: str) -> bool:
    """Mark a reminder done. Returns True if one was found, else False."""
    reminders = _load()
    for r in reminders:
        if r.get("id") == reminder_id:
            r["done"] = True
            _save(reminders)
            return True
    return False

"""Evaluation deal blocks: parse docs/TEST_BLOCKS.md and say whether a study may call a run "confirm"."""
from __future__ import annotations

from pathlib import Path

REGISTER = Path(__file__).resolve().parents[1] / "docs/TEST_BLOCKS.md"
STATUS = ("reserved", "opened", "development")


def parse(text):
    """Rows of the register table (pure)."""
    rows = []
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(cells) != 7 or not cells[0].isdigit():
            continue
        first, last, tables, seeds, studies, opened, status = cells
        if status not in STATUS or int(last) < int(first):
            raise ValueError(f"bad register row: {line}")
        rows.append(dict(first=int(first), last=int(last), tables=tables, seeds=seeds, studies=studies, opened=opened,
                         status=status))
    return rows


def confirm_problem(rows, study, first, last):
    """Why deals first..last may not be called "confirm" for this study, or None (pure)."""
    if not study:
        return "a confirm run needs --study, the ticket that reserved its block"
    hit = [r for r in rows if r["first"] <= last and first <= r["last"]]
    for r in hit:
        if r["status"] == "development":
            return f"deals {first}-{last} are development data, opened by {r['studies']} ({r['opened']})"
        if r["studies"] != study:
            return f"deals {first}-{last} belong to {r['studies']}, not {study}"
    if not any(r["first"] <= first and last <= r["last"] for r in hit):
        return f"deals {first}-{last} are not reserved in docs/TEST_BLOCKS.md"
    return None

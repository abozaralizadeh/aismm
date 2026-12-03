"""Put the Comicbook instruction back on Letters at Low Orbit, Episode 3 (2026-10-07).

What happened: the run at 2026-12-02 00:00 UTC read its memory ("proceed to
2026-10-07"), then opened TODAY's page (2026-12-02) instead, found "not out yet"
and rewrote its POSITION to 2026-12-01. Every run after that trusted the bad
cursor, so the account posted The Wind's Other Door (two intros + episode 7) and
The City Turns Sideways (intro + episode 1 panels 1 to 3) out of order and never
finished Letters at Low Orbit. The brief's own wording ("today's page") invited it.

This script fixes the DATA, which lives in the store, not in the repo:

* memory: back to "Letters at Low Orbit, 2026-10-06 Episode 2 done, next 2026-10-07";
* brief: the date in the URL is the memory's date, never today's, and a page that
  is "not out yet" leaves the position alone.

Dry run by default. It prints the before/after and writes nothing.

    python scripts/reset_comicbook_position.py            # show the changes
    python scripts/reset_comicbook_position.py --apply    # write them
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NAME = "Comicbook"

MEMORY = "\n".join([
    "ARC: Letters at Low Orbit",
    "POSITION: 2026-10-06 Episode 2 panels 4 to 6 published at "
    "https://www.instagram.com/p/Dgayj7sCKJ8/",
    "NEXT: Open https://sandboxes.live/comicbook?date=2026-10-07 (Letters at Low Orbit, "
    "Episode 3) and post Episode 3 panels 1 to 3. Then keep going date by date: "
    "2026-10-08, 2026-10-09 and so on.",
    "COVERED: Letters at Low Orbit intro, Episode 1 panels 1 to 6 (2026-10-05), "
    "Episode 2 panels 1 to 6 (2026-10-06).",
    "LEARNED: Character reference sheet is revealed by clicking #charSheetLink. Operator "
    "requires panel carousels in groups of three with full text, continuing in the first "
    "comment if needed. Preserve panel order and use the page's original panel images.",
    "LEARNED: The archive runs about two months behind today. Never open today's date. "
    "Between 2026-12-02 and 2026-12-03 runs wrongly jumped to today and posted The Wind's "
    "Other Door and The City Turns Sideways out of order. When the archive reaches those "
    "dates, post them normally. If publish says a panel was already published, record it "
    "as done and move on.",
])

_OLD_HEAD = ("Go to https://sandboxes.live/comicbook?date=YYYY-MM-DD (starting at\n"
             "2026-05-13) and read the page.")
_NEW_HEAD = ("Go to https://sandboxes.live/comicbook?date=YYYY-MM-DD and read the page.\n"
             "YYYY-MM-DD is the date in your memory's POSITION, or the day after it once every\n"
             "panel of that date is posted. It is NEVER today's date: the comic archive is far\n"
             "behind today and you are working through it one day at a time, in order. With no\n"
             "memory at all, start at 2026-05-13.")
_MOVING_ON_END = "Re-run steps 1 and 2\non arrival, since a new date may begin a new arc."
_NOT_OUT_YET = ("NOT OUT YET: if a page says the episode is not out yet, you have reached the end of\n"
                "the archive. Post nothing, leave ARC and POSITION exactly as they were, and finish\n"
                "with report_failure. Never change POSITION to a date you did not post from.")


def fix_brief(brief: str) -> str:
    """The brief with the date rule and the not-out-yet rule. Idempotent."""
    nl = "\r\n" if "\r\n" in brief else "\n"
    text = brief.replace("\r\n", "\n")
    text = text.replace(_OLD_HEAD, _NEW_HEAD).replace("today's page", "this date's page")
    if "NOT OUT YET:" not in text and _MOVING_ON_END in text:
        text = text.replace(_MOVING_ON_END, f"{_MOVING_ON_END}\n\n{_NOT_OUT_YET}")
    return text.replace("\n", nl)


def find(store):
    matches = [i for i in store.list_instructions() if i.name == NAME]
    if len(matches) != 1:
        raise SystemExit(f"Expected exactly one instruction named {NAME!r}, found {len(matches)}.")
    return matches[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="write the changes")
    args = parser.parse_args()

    from aismm.store import get_store

    store = get_store()
    instruction = find(store)
    memory = store.get_state(instruction.id).memory or ""
    brief = fix_brief(instruction.brief or "")

    print(f"=== {instruction.name} ({instruction.id})")
    print(f"--- memory before\n{memory}\n--- memory after\n{MEMORY}\n")
    print("--- brief" + (" unchanged" if brief == instruction.brief else " after"))
    if brief != instruction.brief:
        print(brief)
    if not args.apply:
        print("\nDry run. Re-run with --apply to write it.")
        return 0
    fresh = store.get_instruction(instruction.id)  # never write back a stale copy
    fresh.brief = brief
    store.upsert_instruction(fresh)
    store.set_memory(instruction.id, MEMORY)
    print("\nApplied. The next Comicbook run posts Letters at Low Orbit Episode 3.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

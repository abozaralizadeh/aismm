"""Take the "wait for panel 6" rule out of the Comicbook memory.

Panel 6 of 2026-10-07 is linked from the comic page with a garbled address (the
file exists in blob storage under a different name), so every download is a 404.
After the first one the agent wrote into its OWN memory "keep panels 4 to 6
together, do not post 4 and 5 without 6" and then failed every run for six days.

The code now skips an item that is missing at its source (save_media answers
missing_at_source, the prompt says to post the rest and move on). This removes the
memory lines that contradict it, so the next run does not have to argue with
itself. If SandBox has fixed the page by then, panel 6 simply downloads and the
three panels go out together as planned.

It only acts while the memory is still where it was stuck (Letters at Low Orbit,
2026-10-07, panels 1 to 3 posted); anything else and it changes nothing.

    python scripts/unstick_comicbook.py            # show the change
    python scripts/unstick_comicbook.py --apply    # write it
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NAME = "Comicbook"
STUCK_AT = "2026-10-07 Episode 3 panels 1 to 3"
NEXT = ("NEXT: Post Episode 3 panels 4 to 6 from https://sandboxes.live/comicbook?date=2026-10-07 "
        "as one carousel. If save_media says panel 6 is missing at source, post panels 4 and 5 "
        "as the carousel with panel 6's text in the caption in its place, record panel 6 as "
        "missing at source and skipped, and continue with 2026-10-08.")
# Lines the agent wrote while it was waiting, which now contradict the rule.
_DROP = re.compile(r"^\s*(RETRY\b|OPERATOR NOTE APPLIED\b)", re.IGNORECASE)
_WAITING = re.compile(r"\s*Panel 6 source remains missing\.?", re.IGNORECASE)


def fix(memory: str) -> str:
    out = []
    for line in memory.splitlines():
        if _DROP.match(line):
            continue
        if line.strip().upper().startswith("NEXT:"):
            out.append(NEXT)
            continue
        out.append(_WAITING.sub("", line))
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="write the change")
    args = parser.parse_args()

    from aismm.store import get_store

    store = get_store()
    matches = [i for i in store.list_instructions() if i.name == NAME]
    if len(matches) != 1:
        print(f"Expected one instruction named {NAME!r}, found {len(matches)}.")
        return 1
    instruction = matches[0]
    memory = store.get_state(instruction.id).memory or ""
    position = next((l for l in memory.splitlines() if l.upper().startswith("POSITION:")), "")
    if STUCK_AT not in position:
        print(f"Nothing to do: the position has moved on ({position or 'none recorded'}).")
        return 0
    after = fix(memory)
    print(f"=== {instruction.name} ({instruction.id})\n--- before\n{memory}\n--- after\n{after}\n")
    if after == memory:
        print("Already clean.")
        return 0
    if not args.apply:
        print("Dry run. Re-run with --apply to write it.")
        return 0
    store.set_memory(instruction.id, after)
    print("Applied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

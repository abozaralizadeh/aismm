"""Point the Comicbook instruction at the comic's new home and clear the stale 403.

GenBox moved off Azure: https://genbox.azurewebsites.net now answers 403 on every
path, and the same comic is served at https://sandboxes.live (panel images still
come from pkrstr blob storage, unchanged). The Comicbook brief named the old host,
and after the first 403 (2026-11-24) the agent wrote into its memory "do not retry
the blocked URL until access changes", so every run since stopped in about 15
seconds without trying anything.

This script fixes the DATA, which lives in the store, not in the repo:

* every instruction's brief, note and memory: the old host becomes the new one;
* a memory that names the old host (the Comicbook one): the lines that tell the agent to wait for access are
  rewritten so the next run posts Episode 6 panels 4 to 6 from the new source.
  The arc, position, covered episodes and the operator's rules are kept.

Dry run by default: it prints what would change and writes nothing.

    python scripts/fix_comicbook_source.py            # show the changes
    python scripts/fix_comicbook_source.py --apply    # write them
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OLD_HOST = "https://genbox.azurewebsites.net"
NEW_HOST = "https://sandboxes.live"
SOURCE = f"{NEW_HOST}/comicbook?date=YYYY-MM-DD"

# Sentences the agent wrote about the 403. Each one is dropped from the memory line
# it sits in; the rest of the line stays.
_STALE = re.compile(
    r"[^.]*(?:403|access (?:conditions )?change|alternate authorized source|blocked URL|"
    r"No new panel posted on 2026-11-2)[^.]*\.\s*",
    re.IGNORECASE,
)


def fix_memory(memory: str) -> str:
    """The memory with the 403 waiting rule removed and the new source recorded."""
    out = []
    for line in memory.splitlines():
        key, sep, body = line.partition(":")
        if not sep or not _STALE.search(body):
            out.append(line.replace(OLD_HOST, NEW_HOST))
            continue
        kept = _STALE.sub("", body).strip()
        if key.strip().upper() == "NEXT":
            kept = (f"Continue from POSITION using {SOURCE}. The comic moved there from "
                    f"genbox.azurewebsites.net, so the earlier 403 is resolved and is no "
                    f"reason to skip.")
        elif key.strip().upper() == "LEARNED":
            kept = (kept + " " if kept else "") + (
                f"Source is {SOURCE}; panel images come from pkrstr blob storage.")
        if kept:
            out.append(f"{key}: {kept.replace(OLD_HOST, NEW_HOST)}")
    return "\n".join(out)


def plan(store) -> list[tuple]:
    """``(instruction, field, before, after)`` for every value that would change."""
    changes = []
    for instruction in store.list_instructions():
        state = store.get_state(instruction.id)
        brief = instruction.brief or ""
        note = state.note or ""
        memory = state.memory or ""
        if OLD_HOST in brief:
            changes.append((instruction, "brief", brief, brief.replace(OLD_HOST, NEW_HOST)))
        if OLD_HOST in note:
            changes.append((instruction, "note", note, note.replace(OLD_HOST, NEW_HOST)))
        # Only a memory that names the old host is about this. Others can mention a
        # 403 for their own reasons (X billing, a reply restriction) and are left alone.
        fixed = fix_memory(memory) if OLD_HOST in memory else memory
        if fixed != memory:
            changes.append((instruction, "memory", memory, fixed))
    return changes


def apply(store, changes) -> None:
    for instruction, field, _before, after in changes:
        if field == "brief":
            fresh = store.get_instruction(instruction.id)   # never write back a stale copy
            fresh.brief = after
            store.upsert_instruction(fresh)
        elif field == "note":
            store.set_note(instruction.id, after)
        else:
            store.set_memory(instruction.id, after)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="write the changes")
    args = parser.parse_args()

    from aismm.store import get_store

    store = get_store()
    changes = plan(store)
    if not changes:
        print("Nothing to change: no instruction mentions the old host or the 403.")
        return 0
    for instruction, field, before, after in changes:
        print(f"=== {instruction.name} ({instruction.id}) {field}")
        if field == "brief":
            for line in after.splitlines():
                if NEW_HOST in line:
                    print(f"  now: {line.strip()}")
        else:
            print(f"--- before\n{before}\n--- after\n{after}\n")
    if args.apply:
        apply(store, changes)
        print(f"Applied {len(changes)} change(s).")
    else:
        print(f"Dry run: {len(changes)} change(s). Re-run with --apply to write them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The one-off data fix for GenBox moving from Azure to sandboxes.live."""
import importlib.util
from pathlib import Path

from aismm.models import Instruction

_spec = importlib.util.spec_from_file_location(
    "fix_comicbook_source",
    Path(__file__).resolve().parent.parent / "scripts" / "fix_comicbook_source.py")
fix = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fix)

# The live Comicbook memory on 2026-11-28, shortened.
MEMORY = """ARC: The Procession of Borrowed Faces
POSITION: 2026-09-28 Episode 6 panels 4 to 6 remain outstanding; no panel posted.
NEXT: Retry only after access conditions change or an alternate authorized source is provided. This round, no access change or alternate authorized source was supplied, so no post was made. Do not retry the blocked URL https://genbox.azurewebsites.net/comicbook?date=2026-09-28 without such a change.
COVERED: Episode 5 panels 1 to 6 published on 2026-09-27. Episode 6 panels 1 to 3 published on 2026-09-28. No new panel posted on 2026-11-24, 2026-11-25, or 2026-11-28.
LEARNED: Use page panel images only, never generated for panels. The source URL returned HTTP 403 on 2026-11-24. No access change or alternate authorized source was supplied on subsequent runs."""

BRIEF = "Go to https://genbox.azurewebsites.net/comicbook?date=YYYY-MM-DD (starting at\n2026-05-13)"


def test_the_waiting_rule_goes_and_the_position_stays():
    fixed = fix.fix_memory(MEMORY)
    assert "403" not in fixed.replace("earlier 403 is resolved", "")
    assert "alternate authorized source" not in fixed and "genbox.azurewebsites" not in \
        fixed.replace("from genbox.azurewebsites.net", "")
    assert "POSITION: 2026-09-28 Episode 6 panels 4 to 6 remain outstanding" in fixed
    assert "Episode 6 panels 1 to 3 published on 2026-09-28." in fixed
    assert "No new panel posted" not in fixed
    assert "Use page panel images only" in fixed
    assert "https://sandboxes.live/comicbook?date=YYYY-MM-DD" in fixed


def test_dry_run_writes_nothing_and_apply_is_idempotent(store):
    inst = store.upsert_instruction(Instruction(name="Comicbook", brief=BRIEF))
    other = store.upsert_instruction(Instruction(name="X outreach", brief="engage"))
    store.set_memory(inst.id, MEMORY)
    x_memory = ("CURRENT POSITION: no actions, X answered HTTP 402 and replies got 403.\n"
                "NEXT STEP: wait for credits.")
    store.set_memory(other.id, x_memory)                           # a 403 of its own

    changes = fix.plan(store)
    assert {(c[0].id, c[1]) for c in changes} == {(inst.id, "brief"), (inst.id, "memory")}
    assert store.get_instruction(inst.id).brief == BRIEF          # planning writes nothing

    fix.apply(store, changes)
    assert store.get_instruction(inst.id).brief.startswith(
        "Go to https://sandboxes.live/comicbook?date=")
    assert "Do not retry" not in store.get_state(inst.id).memory
    assert store.get_state(other.id).memory == x_memory
    assert fix.plan(store) == []                                   # running again changes nothing

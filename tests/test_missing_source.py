"""An item that is gone at its source never blocks a sequence, and a run that
posted nothing never moves the recorded position.

Both came from Comicbook. Panel 6 of 2026-10-07 is linked from the comic page with
a broken address (the file exists under a different name), so it answers 404 every
time; the agent's own memory said "keep panels 4 to 6 together, wait for panel 6",
and it failed 36 runs in a row. Earlier, on 2026-12-02, a run that posted nothing
rewrote its POSITION to today's date and the account skipped two months of story.
"""
import asyncio

import httpx
import pytest

from aismm.models import Instruction, InstructionTask, Run
from aismm.tools import browse_tool
from aismm.tools.failure_tool import perform_report_failure
from aismm.tools.memory_tool import guard_position, perform_update_memory

BROKEN = ("https://pkrstr.blob.core.windows.net/comicbook-html/"
          "20261007_0334_1e7bf1bf-a08d-4b1f-bb0c0cca?")

DEC_2_BEFORE = """ARC: Letters at Low Orbit
POSITION: 2026-10-06 Episode 2 panels 4 to 6 published at https://www.instagram.com/p/Dgayj7sCKJ8/
NEXT: Proceed to 2026-10-07, read the arc name, and compare it with Letters at Low Orbit."""
# What the 2026-12-02 00:00 run actually wrote after posting nothing.
DEC_2_WRITTEN = """ARC: Letters at Low Orbit
POSITION: 2026-12-01 Episode 2 panels 4 to 6 published at https://www.instagram.com/p/Dgayj7sCKJ8/
NEXT: Retry 2026-12-02 when its episode is available."""


# --- save_media: gone versus failed --------------------------------------------------- #

def _save(monkeypatch, statuses, url=BROKEN):
    """Answer each GET with the next status in ``statuses``."""
    state = {"assets": []}
    answers = iter(statuses)
    calls = []
    monkeypatch.setattr(browse_tool, "is_public_url", lambda u: (True, ""))
    monkeypatch.setattr(browse_tool, "_GONE_PAUSE_SECONDS", 0)
    monkeypatch.setattr(browse_tool, "save_bytes", lambda data, ext: f"/tmp/asset.{ext}")
    monkeypatch.setattr(browse_tool, "public_url", lambda p: f"https://host{p}")

    def handler(request):
        calls.append(str(request.url))
        status = next(answers)
        body = b"\x89PNG\r\n\x1a\n" + b"0" * 64 if status == 200 else b"<Error/>"
        return httpx.Response(status, content=body,
                              headers={"content-type": "image/png" if status == 200
                                       else "application/xml"})

    real = httpx.AsyncClient
    monkeypatch.setattr(browse_tool.httpx, "AsyncClient",
                        lambda *a, **kw: real(*a, **{**kw,
                                                     "transport": httpx.MockTransport(handler)}))
    return asyncio.run(browse_tool.perform_save_media(state, url)), state, calls


def test_a_404_that_stays_404_is_missing_at_source(monkeypatch):
    result, state, calls = _save(monkeypatch, [404, 404])
    assert result["error"] == "missing_at_source" and result["permanent"] is True
    assert len(calls) == 2, "asked twice before calling it gone"
    assert state["missing_at_source"] == [BROKEN]
    assert "Do not wait" in result["message"]


def test_a_410_is_gone_too(monkeypatch):
    result, _state, _calls = _save(monkeypatch, [410, 410])
    assert result["error"] == "missing_at_source"


def test_a_404_that_recovers_is_just_saved(monkeypatch):
    result, state, _calls = _save(monkeypatch, [404, 200])
    assert result["kind"] == "image"
    assert "missing_at_source" not in state


def test_a_server_error_is_not_called_missing(monkeypatch):
    result, state, _calls = _save(monkeypatch, [503])
    assert result["error"] == "download_failed"
    assert "missing_at_source" not in state


# --- report_failure asks once ----------------------------------------------------------- #

@pytest.fixture()
def run_state(store):
    instruction = store.upsert_instruction(Instruction(name="Comicbook"))
    run = store.add_run(Run(instruction_id=instruction.id, account_id="a"))
    from aismm.models import Account, PlatformName
    return {"store": store, "instruction": instruction, "run": run,
            "account": Account(platform=PlatformName.instagram, handle="genaicomicbook")}


def test_failing_over_a_missing_item_is_pushed_back_once(run_state):
    run_state["missing_at_source"] = [BROKEN]
    first = asyncio.run(perform_report_failure(run_state, "panel 6 is unavailable"))
    assert first["status"] == "not_recorded"
    assert "missing at" in first["message"] and "advance your position" in first["message"]
    second = asyncio.run(perform_report_failure(run_state, "nothing else left to post"))
    assert second["status"] == "failed"


def test_other_failures_are_recorded_at_once(run_state):
    result = asyncio.run(perform_report_failure(run_state, "the page did not load"))
    assert result["status"] == "failed"


# --- the recorded position -------------------------------------------------------------- #

def _publish_run(**flags):
    return {"instruction": Instruction(name="Comicbook", task_type=InstructionTask.publish),
            **flags}


def test_the_dec_2_write_is_held_back():
    kept, note = guard_position(_publish_run(), DEC_2_BEFORE, DEC_2_WRITTEN)
    assert "POSITION: 2026-10-06 Episode 2 panels 4 to 6" in kept
    assert "2026-12-01" not in kept.split("NEXT:")[0]
    assert "Retry 2026-12-02" in kept, "the rest of what it wrote is still saved"
    assert "kept" in note


def test_an_appended_position_is_dropped_too():
    appended = DEC_2_BEFORE + "\n\n[stamp] POSITION: 2026-12-01 jumped ahead"
    kept, note = guard_position(_publish_run(), DEC_2_BEFORE, appended)
    assert "2026-12-01" not in kept and note


def test_a_published_run_moves_it():
    new = DEC_2_BEFORE.replace("2026-10-06 Episode 2 panels 4 to 6",
                               "2026-10-07 Episode 3 panels 1 to 3")
    kept, note = guard_position(_publish_run(position_may_advance=True), DEC_2_BEFORE, new)
    assert kept == new and note == ""


def test_skipping_an_item_missing_at_source_moves_it():
    new = DEC_2_BEFORE.replace("2026-10-06 Episode 2 panels 4 to 6",
                               "2026-10-07 panel 6 missing at source, skipped")
    kept, note = guard_position(_publish_run(missing_at_source=[BROKEN]), DEC_2_BEFORE, new)
    assert kept == new and note == ""


def test_an_unchanged_position_passes_through():
    new = DEC_2_BEFORE + "\nRETRY: tried again, panel 6 still 404"
    kept, note = guard_position(_publish_run(), DEC_2_BEFORE, new)
    assert kept == new and note == ""


def test_the_first_run_sets_a_position_freely():
    kept, note = guard_position(_publish_run(), "", DEC_2_WRITTEN)
    assert kept == DEC_2_WRITTEN and note == ""


@pytest.mark.parametrize("task", [InstructionTask.engage, InstructionTask.outreach,
                                  InstructionTask.auto])
def test_engagement_runs_keep_their_own_position(task):
    """An engage run's 'CURRENT POSITION' is how far it read, not a post."""
    old = "CURRENT POSITION: scanned up to December 1."
    new = "CURRENT POSITION: scanned up to December 2."
    state = {"instruction": Instruction(name="Comments", task_type=task)}
    assert guard_position(state, old, new) == (new, "")


def test_the_tool_saves_with_the_old_position_and_says_so(store):
    instruction = store.upsert_instruction(Instruction(name="Comicbook"))
    store.set_memory(instruction.id, DEC_2_BEFORE)
    state = {"store": store, "instruction": instruction}
    result = asyncio.run(perform_update_memory(state, DEC_2_WRITTEN))
    assert result["status"] == "saved" and "position_kept" in result
    saved = store.get_state(instruction.id).memory
    assert "POSITION: 2026-10-06" in saved and "Retry 2026-12-02" in saved


def test_compaction_cannot_reword_the_position(store, monkeypatch):
    from aismm.agent import memory as memory_module

    instruction = store.upsert_instruction(Instruction(name="Comicbook"))
    long_memory = DEC_2_BEFORE + "\n" + "COVERED: lots of history. " * 2000
    store.set_memory(instruction.id, long_memory)

    async def summary(memory, model=None):
        return "ARC: Letters at Low Orbit\nPOSITION: around early October\nNEXT: continue"

    monkeypatch.setattr(memory_module, "compact_memory", summary)
    assert asyncio.run(memory_module.maybe_compact(instruction.id, store)) is True
    saved = store.get_state(instruction.id).memory
    assert "POSITION: 2026-10-06 Episode 2 panels 4 to 6" in saved
    assert "around early October" not in saved

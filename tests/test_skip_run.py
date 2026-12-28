"""A posting run that is simply up to date ends as SKIPPED, not failed.

Comicbook works through a daily comic. Once it catches up with today, most of its
turns have nothing to post. Reported as failures, three of those would trip the stuck
guard and cut it to one try a day, so a new episode could wait up to a day.
"""
import asyncio

import pytest

from aismm import stuck
from aismm.agent.prompts import AUTO_INSTRUCTIONS, MANAGER_INSTRUCTIONS
from aismm.models import (
    Account, Instruction, InstructionTask, PlatformName, PublishMode, Run, RunStatus,
)
from aismm.tools import build_tools
from aismm.tools.memory_tool import perform_update_memory
from aismm.tools.skip_tool import perform_skip_run


@pytest.fixture()
def run_state(store):
    account = store.upsert_account(Account(platform=PlatformName.instagram, handle="comic",
                                           external_id="1"), access_token="x")
    instruction = store.upsert_instruction(Instruction(name="Comicbook",
                                                       publish_mode=PublishMode.live))
    run = store.add_run(Run(instruction_id=instruction.id, account_id=account.id))
    return {"account": account, "instruction": instruction, "store": store, "run": run,
            "assets": []}


def test_the_run_is_recorded_as_skipped_without_an_error(run_state, store):
    asyncio.run(perform_skip_run(run_state, "the 2026-12-29 episode is not out yet"))
    run = store.get_run(run_state["run"].id)
    assert run.status is RunStatus.skipped
    assert run.error == ""
    assert run.caption == "Skipped: the 2026-12-29 episode is not out yet"
    assert run_state["result"]["mode"] == "skipped"       # terminal: no recovery nudge


def test_waiting_for_days_never_makes_the_instruction_stuck(run_state, store):
    account, instruction = run_state["account"], run_state["instruction"]
    for _ in range(10):
        stuck.record(store, instruction, account, RunStatus.skipped, "")
    assert not stuck.is_stuck(store.get_account(account.id), instruction.id)
    assert stuck.skip_reason(instruction, store.get_account(account.id)) == ""


def test_skipping_leaves_the_position_where_it_was(run_state, store):
    instruction = run_state["instruction"]
    store.set_memory(instruction.id, "POSITION: 2026-12-28 panels 4 to 6\nNEXT: go on")
    asyncio.run(perform_update_memory(run_state,
                                      "POSITION: 2026-12-29 waiting\nNEXT: open 2026-12-29"))
    asyncio.run(perform_skip_run(run_state, "not out yet"))
    memory = store.get_state(instruction.id).memory
    assert "POSITION: 2026-12-28 panels 4 to 6" in memory
    assert "NEXT: open 2026-12-29" in memory


def test_a_file_missing_at_its_source_cannot_be_waited_for(run_state, store):
    """That was the 36-run loop, and a skip would hide it from the stuck guard."""
    run_state["missing_at_source"] = ["https://x/panel6.png"]
    result = asyncio.run(perform_skip_run(run_state, "panel 6 is not there yet"))
    assert result["status"] == "not_recorded" and "panel6.png" in result["message"]
    assert "result" not in run_state
    assert store.get_run(run_state["run"].id).status is not RunStatus.skipped


def test_a_run_that_already_posted_stays_published(run_state, store):
    run_state["run"].status = RunStatus.published
    store.update_run(run_state["run"])
    run_state["result"] = {"mode": "live", "url": "https://i/p/1"}
    asyncio.run(perform_skip_run(run_state, "nothing else"))
    assert store.get_run(run_state["run"].id).status is RunStatus.published
    assert run_state["result"]["mode"] == "live"


@pytest.mark.parametrize("task, offered", [
    (InstructionTask.publish, True), (InstructionTask.auto, True),
    (InstructionTask.engage, False), (InstructionTask.outreach, False)])
def test_who_gets_the_tool(run_state, task, offered):
    """Even when the instruction's tool list was saved before the tool existed."""
    run_state["instruction"].task_type = task
    names = {t.name for t in build_tools(run_state, ["get_context"])}
    assert ("skip_run" in names) is offered


def test_the_prompts_no_longer_call_it_a_failure():
    assert "skip_run" in MANAGER_INSTRUCTIONS and "skip_run" in AUTO_INSTRUCTIONS
    failing = MANAGER_INSTRUCTIONS.split("WHEN YOU CANNOT DO THE JOB\n")[1].split("NOTHING NEW YET")[0]
    assert "nothing new" not in failing

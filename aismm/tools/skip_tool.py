"""``skip_run``: end a posting run cleanly because there is nothing to post YET.

A sequential instruction that catches up with its source (a daily comic whose next
episode is not out, a news page with nothing new) has done its job. The only way to
end without a post used to be ``report_failure``, so a normal wait was recorded as a
failure, and three of those in a row made the stuck guard (``aismm.stuck``) cut the
instruction down to one try a day: it would then find new material up to a day late.

This records the run as ``skipped``, which is not a failure: no error, no streak.
"""
from __future__ import annotations

import logging

from agents import function_tool

from ..models import RunStatus
from .registry import register_tool

logger = logging.getLogger("aismm.tools.skip")


async def perform_skip_run(state: dict, reason: str) -> dict:
    """Record the run as skipped, unless it already ended or something is broken."""
    if state.get("result"):
        return {"status": "not_recorded",
                "message": "This run already has its ending, so there is nothing to skip."}
    missing = state.get("missing_at_source") or []
    if missing:
        # Waiting never brings a missing file back, and a skip is silent: it would
        # hide the loop the stuck guard exists to catch.
        return {"status": "not_recorded",
                "message": (
                    f"Not skipped. {len(missing)} item(s) are missing at their source "
                    f"({', '.join(missing[:3])}) and will still be missing next run, so "
                    f"this is not a wait. Post the items that exist and move past the "
                    f"missing one, or call report_failure if nothing is left to post.")}

    run = state["run"]
    instruction = state["instruction"]
    account = state["account"]
    summary = (reason or "").strip() or "Nothing new to post yet."
    line = f"Skipped: {summary}"
    run.status = RunStatus.skipped
    run.caption = run.caption or line      # what the Runs list shows for this row
    run.log = (run.log + "\n" + line).strip()
    state["store"].update_run(run)

    state["result"] = {"mode": "skipped", "reason": summary}
    logger.info("Run skipped, nothing to post yet | instruction='%s' account=%s | %s",
                instruction.name, account.handle or account.external_id, summary)
    return {"status": "skipped",
            "message": "Run recorded as skipped. Nothing was posted, and the next scheduled "
                       "run will look again."}


def _make_skip_run(state: dict):
    @function_tool
    async def skip_run(reason: str) -> dict:
        """End this run WITHOUT posting, because there is nothing new to post YET.

        This is a normal ending, not a failure: you are up to date and the next item
        does not exist yet (today's episode is not out, everything published so far
        is already posted), or the brief or operator note says to skip this turn.
        The next scheduled run looks again.

        Do NOT use it when something went wrong: a page that would not load, media
        you could not download or generate, a refused publish. That is
        ``report_failure``, so the operator hears about it.

        Leave the recorded position in your memory where it is.

        Args:
            reason: One line on what you are waiting for ("the 2026-12-29 episode is
                not out yet; everything up to 2026-12-28 is posted").
        """
        return await perform_skip_run(state, reason)

    return skip_run


register_tool("skip_run", _make_skip_run)

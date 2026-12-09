"""``read_memory`` / ``update_memory`` — the instruction's carry-over notebook.

A recurring instruction ("start at 1 Jan and work through this news site") is
useless if every run starts from zero. The agent therefore keeps a small working
memory per instruction: where it got to, what to do next, what it already
covered. It is written here, persisted by the store, and injected into the next
run's kickoff (see ``agent/prompts.build_kickoff``).

The human's standing **note** is exposed through the same read tool but is
read-only to the agent — it is the human's channel for correcting behaviour
mid-flight without rewriting the brief.

Deterministic work only (no LLM calls in tools, per the repo convention):
summarizing an overgrown memory happens in :mod:`aismm.agent.memory` after the
run, where an LLM call is allowed.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

from agents import function_tool

from .registry import register_tool

logger = logging.getLogger("aismm.tools.memory")

# Guard rail: one tool call can't blow the memory up beyond what the next
# kickoff can carry. The post-run compactor handles gradual growth.
MAX_MEMORY_CHARS = 20_000


# The line a sequential instruction keeps its place on ("POSITION: 2026-10-06
# Episode 2 panels 4 to 6 published", "CURRENT POSITION: ..."), also when an
# appended entry put its "[timestamp]" in front of it.
_POSITION = re.compile(r"^[ \t]*(?:\[[^\]\n]*\][ \t]*)?(?:CURRENT[ \t]+)?POSITION[ \t]*:.*$",
                       re.IGNORECASE | re.MULTILINE)


def keep_position(old: str, new: str) -> str:
    """``new`` with ``old``'s POSITION line put back (returns ``new`` when it matches).

    The first POSITION line goes back to what it was; any other one (an appended
    "POSITION: ...") is dropped, since a reader takes the last. No recorded
    position in ``old`` means there is nothing to keep.
    """
    before = _POSITION.search(old or "")
    if not before:
        return new
    original = before.group(0).strip()
    found = list(_POSITION.finditer(new))
    if found and all(m.group(0).strip() == original for m in found):
        return new
    if not found:
        return before.group(0) + "\n" + new
    first = found[0]
    rest = _POSITION.sub("", new[first.end():])
    return new[:first.start()] + before.group(0) + re.sub(r"\n{3,}", "\n\n", rest)


def guard_position(state: dict, old: str, new: str) -> tuple[str, str]:
    """Keep the recorded position unless this run earned the right to move it.

    On 2026-12-02 a Comicbook run opened today's page instead of the date in its
    memory, found "not out yet", posted nothing, and rewrote POSITION to that
    date. Every later run trusted it and the account jumped two months of story.
    The prompt now forbids that, but a position is the one thing in the memory a
    wrong write cannot be recovered from, so it is held in CODE as well: in a
    publish run, the POSITION line changes only after ``publish`` recorded a
    post (live, staged or previewed) or confirmed the item was already live, or
    after ``save_media`` found an item missing at its source (skipping that is
    the point). Everything else in the memory is the agent's to rewrite.

    Returns ``(text_to_save, note)``; ``note`` is "" when nothing was changed.
    """
    task = getattr(getattr(state.get("instruction"), "task_type", ""), "value",
                   getattr(state.get("instruction"), "task_type", ""))
    if task != "publish":
        return new, ""          # engage/outreach/auto keep a position that is not a post
    if state.get("position_may_advance") or state.get("missing_at_source"):
        return new, ""
    kept = keep_position(old, new)
    if kept == new:
        return new, ""
    return kept, (
        "Saved, but the POSITION line was kept as it was: this run has not published "
        "anything, and only a published (or staged, or confirmed already-live) item moves "
        "the position. Put what you tried and what to do next on the other lines. The "
        "date you work on comes from the memory, never from today's date.")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


# The logic lives in plain functions (the ``perform_publish`` convention) so it is
# unit-testable without an Agents-SDK tool context.
async def perform_read_memory(state: dict) -> dict:
    """Return this instruction's carry-over memory + the operator's note."""
    record = state["store"].get_state(state["instruction"].id)
    return {
        "memory": record.memory or "(empty — this is the first run)",
        "memory_updated_at": (record.memory_updated_at.isoformat()
                              if record.memory_updated_at else None),
        "operator_note": record.note or "(none)",
        "note_updated_at": (record.note_updated_at.isoformat()
                            if record.note_updated_at else None),
    }


async def perform_update_memory(state: dict, memory: str, append: bool = False) -> dict:
    """Persist the agent-written memory, appending or replacing."""
    store = state["store"]
    instruction = state["instruction"]
    text = (memory or "").strip()
    if not text:
        return {"error": "empty_memory", "message": "Nothing to save."}

    if append:
        existing = store.get_state(instruction.id).memory
        text = f"{existing}\n\n[{_stamp()}] {text}".strip()

    previous = store.get_state(instruction.id).memory or ""
    text, position_note = guard_position(state, previous, text)
    if position_note:
        logger.warning("Kept the recorded position for instruction %s: the run tried to "
                       "move it without publishing", instruction.id)

    truncated = False
    if len(text) > MAX_MEMORY_CHARS:
        # Keep the TAIL: the newest entries carry the current position.
        text = text[-MAX_MEMORY_CHARS:]
        truncated = True

    record = store.set_memory(instruction.id, text)
    state["memory_written"] = True
    logger.info("Memory updated for instruction %s (%d chars%s)",
                instruction.id, len(text), ", truncated" if truncated else "")
    result = {"status": "saved", "chars": len(record.memory), "truncated": truncated}
    if position_note:
        result["position_kept"] = position_note
    return result


def _make_read_memory(state: dict):
    @function_tool
    async def read_memory() -> dict:
        """Read this instruction's carry-over memory and the human's note.

        The memory is what YOU wrote on previous runs: how far you got, what to
        do next, and what you already covered. Read it before deciding what to
        post so you CONTINUE the work instead of repeating it.

        The note is written by the human operator and is a standing correction
        to follow (for example "prefer sources from the last 48 hours"). Treat it
        as an override of your default behaviour. You cannot edit it.
        """
        return await perform_read_memory(state)

    return read_memory


def _make_update_memory(state: dict):
    @function_tool
    async def update_memory(memory: str, append: bool = False) -> dict:
        """Save what the NEXT run needs to know. Call this before you publish.

        Write the state of the work, not a diary of this run. Keep it compact and
        factual — something like:

            CURRENT POSITION: covered news up to 2026-03-14.
            NEXT STEP: continue with 2026-03-15 onward.
            COVERED: 03-12 election piece, 03-13 budget piece, 03-14 weather.
            LEARNED: the archive paginates 20 per page; ?page=N works.

        Args:
            memory: The full replacement memory (or the text to add when
                ``append`` is true). Include the position and the next step —
                without them the next run cannot continue your work.
            append: True to add to the existing memory under a timestamp instead
                of replacing it. Use replace when you can restate the whole
                picture concisely; that keeps the memory small.
        """
        return await perform_update_memory(state, memory, append)

    return update_memory


register_tool("read_memory", _make_read_memory)
register_tool("update_memory", _make_update_memory)


# --- attachments ------------------------------------------------------------- #

async def perform_read_attachment(state: dict, filename: str) -> dict:
    """Full extracted text of one file attached to this instruction."""
    files = state.get("attachments")
    if files is None:
        files = state["store"].list_instruction_files(state["instruction"].id)
    wanted = (filename or "").strip().lower()
    match = next((f for f in files if f.filename.lower() == wanted), None)
    if match is None:
        available = ", ".join(f.filename for f in files) or "none"
        return {"error": "not_found",
                "message": f"No attachment named {filename!r}. Attached: {available}."}
    if not match.text:
        return {"filename": match.filename, "purpose": match.purpose.value,
                "content_type": match.content_type, "text": "",
                "message": ("This file has no extracted text. If it is an image, use it as a "
                            f"reference instead — asset_path: {match.asset_path}")}
    return {"filename": match.filename, "purpose": match.purpose.value,
            "content_type": match.content_type, "chars": len(match.text),
            "text": match.text}


def _make_read_attachment(state: dict):
    @function_tool
    async def read_attachment(filename: str) -> dict:
        """Read a file the human attached to this instruction, in full.

        The kickoff lists every attachment with a short excerpt; call this for the
        whole text of one (a brand guide, a PDF of source material, a price list).
        Reference *images* have no text — pass their asset_path to generate_image
        or create_video_sequence instead.

        Args:
            filename: The name shown in the attachment list.
        """
        return await perform_read_attachment(state, filename)

    return read_attachment


register_tool("read_attachment", _make_read_attachment)

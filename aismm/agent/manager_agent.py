"""Build + run the autonomous manager agent for one (account, instruction) pair.

Autonomy recipe borrowed from ComicBook: one high-``max_turns`` ``Runner.run`` over
a tool-equipped agent, followed by DETERMINISTIC RECOVERY — if the model finished
without calling ``publish`` (no terminal result recorded on ``state``), we nudge it
once more with an explicit instruction to finish.
"""
from __future__ import annotations

import logging

from agents import Agent, Runner, trace
from agents.exceptions import ModelBehaviorError

from ..attachments import build_agent_input, looks_like_unsupported_file_input
from ..config import VideoSettings, settings
from ..llm import STATELESS_RUN_CONFIG, agent_model_settings, build_model_for
from ..llm_access import can_select, env_config, env_provider_config
from ..models import (
    ENV_IMAGE_ID, ENV_LLM_ID, ENV_VIDEO_ID, Account, Instruction, InstructionTask, Run,
    RunStatus,
)
from ..platforms.registry import get_platform
from ..store.base import Store
from ..tools import build_tools, video_config
from ..tools.browse_tool import close_browser
from .memory import maybe_compact
from .prompts import (AUTO_INSTRUCTIONS, ENGAGEMENT_INSTRUCTIONS, MANAGER_INSTRUCTIONS,
                      OUTREACH_INSTRUCTIONS, build_auto_kickoff, build_engagement_kickoff,
                      build_kickoff, build_outreach_kickoff, build_performance_block)

logger = logging.getLogger("aismm.agent")

MAX_TURNS = 30


# What an engagement run needs a tool for, and the capability that says the
# platform can do it at all. Keyed by the READ tool, since a run that cannot read
# cannot reply either.
_ENGAGEMENT_TOOLS = {
    "instagram": [("supports_comments", "instagram_recent_comments", "comments"),
                  ("supports_dms", "instagram_dms", "direct messages")],
    "twitter": [("supports_comments", "x_replies", "replies and mentions"),
                ("supports_dms", "x_dms", "direct messages")],
    "reddit": [("supports_dms", "reddit_dms", "direct messages")],
    "youtube": [("supports_comments", "youtube_comments", "comments")],
}


def _engagement_gaps(caps, tool_names: set, account: Account) -> list[str]:
    """Things this platform CAN do that this run has no tool for.

    Reported live: an engage run summarised "scanned ... and inbound DMs; no new
    comments or DMs needed replies" on an account with unanswered DMs. The DM
    tools were never in its tool set — the instruction had narrowed its tool
    selection before those tools existed, and `build_tools` only ever offers what
    was ticked — so the run truthfully found nothing, having never looked.

    Telling the agent what it is missing is the difference between a misleading
    summary and one the operator can act on.
    """
    gaps = []
    for capability, tool, what in _ENGAGEMENT_TOOLS.get(account.platform.value, []):
        if getattr(caps, capability, False) and tool not in tool_names:
            gaps.append(f"{what} (no `{tool}` tool this run)")
    return gaps


def _performance_block(store: Store, account: Account) -> str:
    """Render the "how recent posts did" kickoff section for this account.

    Best-effort: the feedback loop is a helpful nudge, never a precondition for a
    run, so any store hiccup yields no block rather than failing the run.
    """
    try:
        from ..tools.performance_tool import recent_performance_runs

        return build_performance_block(recent_performance_runs(store, account.id))
    except Exception as exc:  # noqa: BLE001 - a metrics read must never block a run
        logger.warning("Could not build the performance summary for %s: %s",
                       account.handle or account.external_id, exc)
        return ""


def _trace_name(instruction: Instruction) -> str:
    """What this run is called in LangSmith: the instruction's own name.

    The SDK names every trace ``Agent workflow`` by default, so the trace list was
    one column of identical rows — useless for the thing a trace list is for,
    which is finding the run you are looking for. The account, platform, task and
    run id ride along as METADATA (filterable, and shown on the trace), so the
    name stays the one word an operator thinks in.
    """
    return (instruction.name or "").strip() or "AISMM run"


def _trace_metadata(instruction: Instruction, account: Account, run: Run,
                    task: InstructionTask) -> dict:
    """Everything needed to get from a trace back to the row that produced it."""
    return {
        "instruction": instruction.name,
        "instruction_id": instruction.id,
        "task": getattr(task, "value", str(task)),
        "account": account.handle or account.external_id,
        "platform": account.platform.value,
        "run_id": run.id,
        "workspace_id": instruction.workspace_id,
    }


_NO_LLM_MESSAGE = (
    "No LLM connection is available for this instruction. Add one in "
    "Settings → LLM connections and select it, or ask the owner to share the "
    "deployment model with you."
)


def _resolve_model(instruction: Instruction, store: Store):
    """Return the Responses model this instruction may use, or ``None``.

    ``None`` means no accessible LLM — the run must fail with a clear message
    rather than silently falling back to the deployment default (the owner
    controls who may use it).
    """
    cfg_id = instruction.llm_config_id or ENV_LLM_ID
    cfg = store.get_llm_config(cfg_id)
    if cfg is None:
        # The env sentinel resolves even before its row is created; any other
        # missing id means the connection was deleted — no fallback.
        if cfg_id != ENV_LLM_ID:
            return None
        cfg = env_config()
    # A scheduled run acts on behalf of the instruction's workspace: the config
    # must be owned by / shared with that workspace or its creator. SSO-off means
    # a single local operator who owns everything.
    workspace = store.get_workspace(instruction.workspace_id)
    creator = workspace.created_by if workspace else ""
    is_owner = (not settings.auth.enabled) or settings.auth.is_owner(creator)
    member_ids = {instruction.workspace_id, ""}
    if not can_select(cfg, creator, member_ids, is_owner=is_owner):
        return None
    llm = store.resolve_llm_settings(cfg_id)
    if llm is None:
        return None
    return build_model_for(llm)


def _resolve_provider(instruction: Instruction, store: Store, kind: str):
    """Resolve the image/video connection this instruction may use, or ``None``.

    Mirrors ``_resolve_model``'s access gate, but image/video are OPTIONAL: ``None``
    just leaves the generation tool absent (an unconfigured, deleted or inaccessible
    connection is not a run failure — unlike the mandatory LLM). Empty selection
    resolves to the deployment ``.env`` sentinel, gated like any other connection.
    """
    env_id = ENV_IMAGE_ID if kind == "image" else ENV_VIDEO_ID
    selected = (instruction.image_config_id if kind == "image"
                else instruction.video_config_id)
    cfg_id = selected or env_id
    cfg = store.get_provider_config(cfg_id)
    if cfg is None:
        # The env sentinel resolves even before its row exists; any other missing
        # id means the connection was deleted — no fallback, just disable the tool.
        if cfg_id != env_id:
            return None
        cfg = env_provider_config(kind)
    workspace = store.get_workspace(instruction.workspace_id)
    creator = workspace.created_by if workspace else ""
    is_owner = (not settings.auth.enabled) or settings.auth.is_owner(creator)
    member_ids = {instruction.workspace_id, ""}
    if not can_select(cfg, creator, member_ids, is_owner=is_owner):
        return None
    return (store.resolve_image_settings(cfg_id) if kind == "image"
            else store.resolve_video_settings(cfg_id))


def _resolve_git(instruction: Instruction, store: Store):
    """The Git connection this instruction's repository tools read through, or ``None``.

    Same access gate as the other connections, with one difference that matters:
    there is NO deployment default. An empty selection is "no git access", not
    "the .env token" — a token that reads private code is granted per instruction.
    ``None`` just leaves the git tools out of the run.
    """
    cfg_id = instruction.git_config_id
    if not cfg_id:
        return None
    cfg = store.get_provider_config(cfg_id)
    if cfg is None or cfg.kind != "git":
        return None
    workspace = store.get_workspace(instruction.workspace_id)
    creator = workspace.created_by if workspace else ""
    is_owner = (not settings.auth.enabled) or settings.auth.is_owner(creator)
    if not can_select(cfg, creator, {instruction.workspace_id, ""}, is_owner=is_owner):
        logger.warning("Git connection %s is not accessible to instruction '%s'; "
                       "the git tools are off for this run", cfg_id, instruction.name)
        return None
    return store.resolve_git_settings(cfg_id)


class ContentFiltered(RuntimeError):
    """The model provider's content filter stopped the agent's reply, twice."""


#: Added to the kickoff when the first attempt was cut off by the content filter.
#: Seen live on "Sahar Psicology Generic" (run b4848427): the Responses stream ended
#: with ``response.incomplete`` / ``reason='content_filter'`` and the SDK raised
#: ModelBehaviorError, which failed the run with that raw text and nothing else.
CONTENT_FILTER_NOTE = (
    "NOTE: a first attempt at this run was stopped partway by the model provider's "
    "content filter, so start again and finish it. Write about sensitive subjects "
    "(mental health, disorders, trauma, bodies, food, death) in calm, clinical, "
    "educational language: no graphic detail of symptoms, no self-harm or suicide "
    "methods, no abuse or sexual content, no first-person crisis scenes, and no "
    "content about minors beyond general, supportive facts."
)


def content_filtered(exc: BaseException) -> bool:
    """True when the run died because the provider's content filter cut the reply."""
    return isinstance(exc, ModelBehaviorError) and "content_filter" in str(exc)


def _content_filter_retry_input(agent_input, state: dict):
    assets = [a for a in state.get("assets", []) if a.get("path")]
    note = CONTENT_FILTER_NOTE
    if assets:
        note += (" Media already made in this run, reuse it if it fits: "
                 + ", ".join(f"{a['path']} ({a.get('kind', 'media')})" for a in assets[-6:])
                 + ".")
    if isinstance(agent_input, list):
        return agent_input + [{"role": "user", "content": note}]
    return f"{agent_input}\n\n{note}"


async def run_for_account(account: Account, instruction: Instruction, store: Store, run: Run,
                          prompt_override: str = "") -> dict:
    """Run the agent once for one account. Returns the terminal result dict.

    The publish tool records the outcome on ``state["result"]`` (and persists the
    Run / StagedPost). This function returns that result (or an error dict).

    ``prompt_override`` replaces the composed kickoff verbatim — the dashboard's
    retry, where an operator re-sends a failed run's prompt after editing it.
    Memory and the operator note are NOT re-inlined in that case: the point is to
    send exactly what is in the box, so what you read is what the agent gets.
    """
    caps = get_platform(account.platform).capabilities_for(account)
    task = instruction.task_type
    engage = task is InstructionTask.engage
    outreach = task is InstructionTask.outreach
    auto = task is InstructionTask.auto
    state: dict = {
        "account": account,
        "instruction": instruction,
        "store": store,
        "run": run,
        "assets": [],
    }
    # Resolve the model this instruction may use BEFORE any work. No accessible
    # LLM is a clear failure, never a silent fallback to the deployment default
    # (the owner controls who may use it).
    model = _resolve_model(instruction, store)
    if model is None:
        logger.error("No accessible LLM for instruction '%s' (config=%r) — failing run",
                     instruction.name, instruction.llm_config_id or ENV_LLM_ID)
        run.status = RunStatus.failed
        run.error = _NO_LLM_MESSAGE
        run.log = (run.log + "\nFAILED: no LLM connection available.").strip()
        store.update_run(run)
        return {"error": "no_llm", "message": _NO_LLM_MESSAGE}
    state["model"] = model
    # Image/video connections are OPTIONAL — None just disables the generation
    # tool. Resolve BEFORE build_tools (which gates those tools) and make the video
    # pool active for the whole run via the ContextVar; an empty VideoSettings when
    # None means "no accessible video connection", so the video tools stay off
    # rather than silently falling back to the .env pool. Reset in the finally.
    state["image_settings"] = _resolve_provider(instruction, store, "image")
    video_settings = _resolve_provider(instruction, store, "video")
    state["video_settings"] = video_settings
    state["git_settings"] = _resolve_git(instruction, store)
    video_token = video_config._ACTIVE.set(
        video_settings if video_settings is not None else VideoSettings())
    instruction_state = store.get_state(instruction.id)
    attachments = store.list_instruction_files(instruction.id)
    state["attachments"] = attachments
    if auto:
        agent_name, instructions, build = "SocialManager", AUTO_INSTRUCTIONS, build_auto_kickoff
    elif engage:
        agent_name, instructions, build = ("SocialEngager", ENGAGEMENT_INSTRUCTIONS,
                                           build_engagement_kickoff)
    elif outreach:
        agent_name, instructions, build = ("SocialOutreach", OUTREACH_INSTRUCTIONS,
                                           build_outreach_kickoff)
    else:
        agent_name, instructions, build = "SocialManager", MANAGER_INSTRUCTIONS, build_kickoff
    tools = build_tools(state, instruction.tools)
    agent = Agent(
        name=agent_name,
        instructions=instructions,
        tools=tools,
        model=model,
        model_settings=agent_model_settings(temperature=0.8),
    )
    tool_names = {getattr(t, "name", "") for t in tools}
    # finish_engagement checks this against what was actually READ, so a run
    # cannot end claiming it checked an inbox it never opened.
    state["tool_names"] = tool_names
    if prompt_override.strip():
        # A retry sends exactly what the operator edited — no memory, note or
        # performance is re-inlined, so what they read in the box is what runs.
        kickoff = prompt_override.strip()
    else:
        build_kwargs = dict(account=account, instruction=instruction,
                            platform_caps=caps, state=instruction_state, files=attachments)
        # What this run genuinely CANNOT do, so the agent does not report having
        # checked something it was never given a tool for. An instruction that
        # narrowed its tool list before a tool existed never receives it, and the
        # run then truthfully says "no DMs needed replies" having never looked.
        if engage or auto:
            gaps = _engagement_gaps(caps, tool_names, account)
            if gaps:
                logger.warning(
                    "Instruction %r cannot check %s on %s: the tool is not enabled for this "
                    "instruction. Tick it in the instruction's tool list, or clear the list "
                    "to allow every tool.",
                    instruction.name, "; ".join(gaps), account.handle or account.external_id)
            build_kwargs["unavailable"] = gaps
        # Close the feedback loop: a run that may PUBLISH sees how its recent posts
        # performed, from turn one. Engage and outreach runs post nothing, so they
        # are skipped (and their kickoff builders take no performance kwarg).
        if not (engage or outreach):
            build_kwargs["performance"] = _performance_block(store, account)
        kickoff = build(**build_kwargs)
    # Keep the exact prompt on the Run: debugging a failure means seeing what the
    # agent was told, not what the instruction says now. run.prompt always stays
    # plain text even when the model also receives files natively.
    run.prompt = kickoff
    store.update_run(run)
    agent_input, attached_natively, fell_back = build_agent_input(kickoff, attachments)
    logger.info("Agent ready: %d tool(s) [%s], memory=%d chars, note=%s, files=%d "
                "(%d attached natively, %d as text)",
                len(agent.tools), ", ".join(getattr(t, "name", "?") for t in agent.tools),
                len(instruction_state.memory or ""),
                "yes" if (instruction_state.note or "").strip() else "no",
                len(attachments), len(attached_natively), len(fell_back))
    if attached_natively:
        logger.info("Attached natively to the model: %s", ", ".join(attached_natively))
    if fell_back:
        logger.info("Too large/unreadable to attach natively, using extracted text: %s",
                    ", ".join(fell_back))

    # ONE LangSmith trace per run, named after the INSTRUCTION. Every trace used
    # to arrive as the SDK's default "Agent workflow", so a list of them said
    # nothing about which instruction, account or run each one was — and the
    # recovery nudge and the memory compaction below came in as SEPARATE traces
    # again, detached from the run they belong to. One `trace()` around the whole
    # thing fixes both: name in the list, ids in the metadata, group_id = the Run
    # so a retry and its original sit together.
    with trace(_trace_name(instruction), group_id=run.id,
               metadata=_trace_metadata(instruction, account, run, task)):
        try:
            try:
                result = await Runner.run(agent, agent_input, max_turns=MAX_TURNS,
                                          run_config=STATELESS_RUN_CONFIG)
            except Exception as exc:  # noqa: BLE001 - only retry the specific failure we can fix
                if isinstance(agent_input, list) and looks_like_unsupported_file_input(str(exc)):
                    logger.warning("Deployment rejected native file input (%s) — retrying as "
                                   "text-only", exc)
                    result = await Runner.run(agent, kickoff, max_turns=MAX_TURNS,
                                              run_config=STATELESS_RUN_CONFIG)
                elif content_filtered(exc) and state.get("result"):
                    # The run already reached its ending; only the closing words were cut.
                    logger.warning("Content filter cut the reply after the run had ended: %s",
                                   exc)
                    result = None
                elif content_filtered(exc):
                    logger.warning("Content filter stopped the agent's reply; retrying the run "
                                   "once with a calmer framing: %s", exc)
                    run.log = (run.log + "\nThe model provider's content filter stopped the "
                               "first attempt; retried once.").strip()
                    try:
                        result = await Runner.run(
                            agent, _content_filter_retry_input(agent_input, state),
                            max_turns=MAX_TURNS, run_config=STATELESS_RUN_CONFIG)
                    except Exception as again:  # noqa: BLE001
                        if not content_filtered(again):
                            raise
                        if not state.get("result"):
                            raise ContentFiltered(
                                "The model provider's content filter (Azure OpenAI, reason "
                                "content_filter) stopped the agent's reply twice, so nothing "
                                "was published. This happens on sensitive topics; soften the "
                                "brief or this topic's wording, or check the content filter "
                                "settings on the model deployment.") from again
                        result = None
                else:
                    raise

            # --- deterministic recovery: ensure the run reached a terminal publish ---
            if not state.get("result"):
                assets = state.get("assets", [])
                asset_hint = (
                    f"You already have media at: {assets[-1]['path']} "
                    f"(kind={assets[-1]['kind']}) — use it if it fits the brief."
                    if assets else ""
                )
                memory_hint = (
                    "" if state.get("memory_written")
                    else "Also call update_memory with where you got to. "
                )
                if auto:
                    nudge = (
                        "You did not finish this run. " + memory_hint +
                        "End it now with exactly one terminal call, matching the ONE job you "
                        "did this run:\n"
                        "- publish, IF you produced a real post that satisfies the brief. "
                        + asset_hint +
                        "\n- finish_engagement, IF you were replying to comments/mentions — "
                        "including when there was nothing new to answer.\n"
                        "- skip_run, IF the job was a post and there is nothing new to post yet.\n"
                        "- report_failure, only if something stopped you from doing either job "
                        "at all. Do NOT publish a post that describes a problem or invents "
                        "content you could not fetch."
                    )
                elif engage:
                    nudge = (
                        "You did not finish this run. " + memory_hint +
                        "End it now with exactly one terminal call:\n"
                        "- finish_engagement, once you have replied to (or staged replies for) "
                        "the new comments/mentions worth answering — including when there was "
                        "nothing new to answer, which is a normal, correct outcome.\n"
                        "- report_failure, only if something stopped you from doing the job at "
                        "all (the account would not load, every read was refused)."
                    )
                elif outreach:
                    nudge = (
                        "You did not finish this run. " + memory_hint +
                        "End it now with exactly one terminal call:\n"
                        "- finish_engagement, once you have engaged (or staged replies for) the "
                        "other accounts' posts worth engaging — including when you found nothing "
                        "worth engaging, which is a normal, correct outcome.\n"
                        "- report_failure, only if something stopped you from doing the job at "
                        "all (search would not run, every read was refused)."
                    )
                else:
                    nudge = (
                        "You did not finish this run. " + memory_hint +
                        "End it now with exactly one terminal call:\n"
                        "- publish, IF you have a real post that satisfies the brief. "
                        + asset_hint +
                        "\n- skip_run, if you are up to date and there is nothing new to post "
                        "yet.\n"
                        "- report_failure, if you could not carry out the instruction. "
                        "Do NOT publish a post that describes the problem, apologises, or "
                        "substitutes invented content for what you failed to fetch — a "
                        "failed run is the correct outcome there."
                    )
                logger.info("Recovery nudge for account=%s instruction=%s", account.id, instruction.id)
                # Continue the SAME conversation so prior tool outputs/assets are retained.
                follow_up = result.to_input_list() + [{"role": "user", "content": nudge}]
                try:
                    await Runner.run(agent, follow_up, max_turns=8,
                                     run_config=STATELESS_RUN_CONFIG)
                except Exception as exc:  # noqa: BLE001
                    if not content_filtered(exc):
                        raise
                    # Fall through to the no-terminal-call ending, which records it.
                    logger.warning("Content filter stopped the recovery nudge: %s", exc)
        finally:
            # Tear the browser down inside THIS event loop (the AIBlog lesson): a
            # Chromium subprocess finalized later by GC raises "Event loop is closed".
            await close_browser(state)
            # Drop the per-run video pool so it never bleeds into the next run's context.
            video_config._ACTIVE.reset(video_token)

        if not state.get("memory_written"):
            logger.warning("Agent did NOT update memory for instruction %s — the next run "
                           "will not know where this one got to", instruction.id)
        # Summarize an overgrown memory now, so the next kickoff stays small. Never
        # fatal — a failed compaction leaves the memory untouched.
        await maybe_compact(instruction.id, store, model=model)

    if state.get("result"):
        return state["result"]

    # Neither terminal tool was called even after the nudge. That is a failed
    # run, recorded as one — not a silent no-op the operator never sees.
    if auto:
        ending = "publish, finish_engagement, skip_run or report_failure"
    elif engage or outreach:
        ending = "finish_engagement or report_failure"
    else:
        ending = "publish, skip_run or report_failure"
    message = (f"The agent ended without calling {ending}. "
               "Check the tool errors above for what blocked it.")
    logger.error("Run ended with no terminal call | instruction='%s' account=%s",
                 instruction.name, account.handle or account.external_id)
    run.status = RunStatus.failed
    run.error = message
    run.log = (run.log + "\nFAILED: no terminal tool call.").strip()
    store.update_run(run)
    return {"error": "no_terminal_call", "message": message}

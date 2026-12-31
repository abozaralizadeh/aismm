"""``publish`` — the single terminal tool. Autonomy + a code-enforced guardrail.

The agent always calls this to finish a post, but the real side effect is gated by
the instruction's ``publish_mode`` (configured per-instruction in the dashboard):

* ``dry_run``  -> save a StagedPost(preview); never touch the platform API.
* ``approval`` -> save a StagedPost(pending_approval); a human clicks Approve in
                  the dashboard, which triggers the actual publish.
* ``live``     -> publish immediately via the platform integration.

Platform / store imports are lazy to keep the tool layer decoupled.
"""
from __future__ import annotations

import logging
import re

from agents import function_tool

from .. import captions, cooldown, disclosure, media, publish_ledger, schedules, tokens
from ..assets import exists as asset_exists
from ..assets import kind_from_path, read_bytes, save_bytes
from ..config import settings
from ..models import PublishMode, RunStatus, StagedPost, StagedStatus
from ..platforms.instagram import RateLimited
from .registry import register_tool

logger = logging.getLogger("aismm.tools.publish")

# A post that went out despite a rate-limit error still means the app is throttled.
RECONCILED_COOLDOWN_SECONDS = 3600


# A caption that narrates the agent's own trouble is a bug report, not a post —
# and it goes to real followers. The prompt tells the agent to call
# report_failure instead; this is the backstop for when it doesn't.
#
# Deliberately narrow: a failure verb must be attached to an operational object
# ("unable to retrieve"), so ordinary copy survives — "I couldn't believe the
# sunrise" does not match, and neither does news about someone else's failure.
_FAILURE_VERBS = (r"(fetch|retrieve|access|load|download|read|find|obtain|generate|"
                  r"create|produce|publish|extract)")

_META_CAPTION_PATTERNS = (
    # First person: the agent narrating its own trouble. "Rescue crews could not
    # find survivors" is news about someone else and must NOT match.
    re.compile(r"\b(i|we)\s+(was |were |am |are )?(unable to|could ?n[o']?t|failed to|"
               r"can ?n[o']?t|was not able to)\s+" + _FAILURE_VERBS + r"\b", re.IGNORECASE),
    # Subject-less, at the start of the caption or a sentence — same voice.
    re.compile(r"(^|[.!?\n]\s*)(unable to|could ?n[o']?t|failed to|was not able to)\s+"
               + _FAILURE_VERBS + r"\b", re.IGNORECASE),
    re.compile(r"\b(browse_page|save_media|generate_image|generate_video|report_failure|"
               r"read_memory|update_memory)\b", re.IGNORECASE),
    re.compile(r"\bas an ai (language )?(model|assistant)\b", re.IGNORECASE),
    re.compile(r"\bi (apolog(ise|ize)|am sorry|'m sorry)\b", re.IGNORECASE),
    re.compile(r"\b(placeholder (post|content|image)|dummy (post|content)|"
               r"technical (issue|difficulties|problem))\b", re.IGNORECASE),
)


# Story DIALOGUE is not the agent talking. A comic caption carries the panel's
# lines word for word ("BEX: I am sorry."), and a character apologising or
# saying "I couldn't find it" is the story, not a bug report. Run 756e5e3e was
# refused for exactly that and the next run reworded the comic's own text to
# get past the check. So quoted spans and `Name: line` speaker lines are taken
# out before matching. Quotes never cross a line, so one stray quote mark can't
# hide the rest of the caption. Labels the agent itself would write ("Note:",
# "Update:") are NOT speakers and stay checked.
_QUOTED_SPANS = re.compile(r'"[^"\n]*"|“[^”\n]*”|«[^»\n]*»|„[^“”\n]*[“”]|(?<!\w)‘[^’\n]*’(?!\w)')
_SPEAKER_LINE = re.compile(
    r"^[ \t]*(?:[-•*>][ \t]*)?"                         # optional bullet
    r"(?P<name>[^\W\d_][\w’'.]*(?:[ \t]+[^\W\d_][\w’'.]*){0,2})"  # one to three words
    r"[ \t]*(?:\([^)\n]*\))?[ \t]*:"                    # optional "(whispering)", then ':'
    r".*$", re.MULTILINE)
# A label containing any of these words is the agent's own voice ("Note:",
# "Quick update:", "Heads up:"), never a character's name.
_LABEL_WORDS = frozenset({
    "note", "notes", "update", "updates", "edit", "ps", "p.s", "fyi", "error", "errors",
    "warning", "status", "disclaimer", "caption", "important", "heads", "admin", "info",
    "reminder", "sorry", "apology", "apologies", "issue", "issues", "problem", "today",
    "post", "editor's", "editor’s",
})


def _is_speaker(name: str) -> bool:
    words = name.split()
    if any(w.lower().rstrip(".") in _LABEL_WORDS for w in words):
        return False
    # A character's name is capitalised. "and then she said:" is narration.
    return all(w[0].isupper() for w in words)


def _without_dialogue(caption: str) -> str:
    text = _QUOTED_SPANS.sub(" ", caption or "")
    return _SPEAKER_LINE.sub(
        lambda m: "" if _is_speaker(m.group("name")) else m.group(0), text)


def meta_caption_reason(caption: str) -> str:
    """Return the offending phrase if this caption is about the agent's own failure."""
    text = _without_dialogue(caption)
    for pattern in _META_CAPTION_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return ""


def _normalize_image_for(asset_path: str, caps, platform_name: str,
                         placement: str = "feed") -> str:
    """Re-encode an image to what ``platform_name`` accepts; return the new path.

    The aspect limits depend on the PLACEMENT. A story is 9:16 while the feed
    bottoms out at 4:5, so applying the feed's minimum to a story pads it to
    pillarbox — the post succeeds and looks broken, which is worse than failing.
    A platform that doesn't declare story limits keeps using the feed ones.

    Returns the original path unchanged when the platform declares no image
    constraints, or when conversion fails — a publish attempt with the original
    file gives a better error than failing here.
    """
    if not (caps.image_formats or caps.max_image_bytes or caps.min_image_ratio):
        return asset_path
    min_ratio, max_ratio = caps.min_image_ratio, caps.max_image_ratio
    if placement == "story" and caps.story_min_image_ratio is not None:
        min_ratio = caps.story_min_image_ratio
        max_ratio = caps.story_max_image_ratio or max_ratio
    try:
        converted = media.normalize_image(
            read_bytes(asset_path),
            max_bytes=caps.max_image_bytes,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
            max_width=caps.max_image_width,
        )
    except Exception as exc:  # noqa: BLE001 - never block a post on conversion
        logger.warning("Image conversion for %s failed (%s); using the original",
                       platform_name, exc)
        return asset_path

    new_path = save_bytes(converted, caps.image_formats[0] if caps.image_formats else "jpg")
    logger.info("Converted image for %s: %s -> %s (%d bytes)",
                platform_name, asset_path, new_path, len(converted))
    return new_path


def _schedule_advice(instruction) -> str:
    """Name the likely cause when an instruction fires often enough to trip limits.

    Counted from the schedule's real fires, not matched on its wording: a widget
    schedule says "every hour", which no list of "every 1h"-style strings catches.
    Every two hours (12 a day) or more often is the threshold it always had.
    """
    schedule = getattr(instruction, "schedule", "") or ""
    per_day = schedules.fires_per_day(schedule)
    if per_day >= 12:
        return (f" This instruction runs '{schedules.label(schedule)}' (about "
                f"{round(per_day)} times a day) — that is far more often than a single "
                f"account can publish. Lengthen the schedule.")
    return ""


async def _confirm_duplicate(account, store, platform, digests: list[str]):
    """A ledger hit, but only if the post it refers to is STILL on the account.

    Returns ``(index, entry, confirmed)`` or ``None``. ``confirmed`` distinguishes
    *the earlier post is definitely still live* from *we could not check* — they
    are not the same claim and must not produce the same message. Telling the
    agent "this was ALREADY published, advance your position" on an unverified
    guess is how a panel gets skipped out of a sequence permanently.

    The ledger records what we published; it cannot know that a human went and
    deleted a post by hand. Blocking on a stale record would make that content
    unpublishable forever, so before refusing we ask the platform whether the
    recorded post is still there, and drop the entry if it is gone. Only the
    refusal path pays for this call, which is rare.
    """
    while True:
        duplicate = publish_ledger.find_any(account, digests)
        if not duplicate:
            return None
        index, entry = duplicate
        external_id = entry.get("id", "")

        alive = None
        if external_id:
            try:
                access_token = await tokens.valid_access_token(account, store)
                alive = (await platform.post_exists(access_token, account, external_id)
                         if access_token else None)
            except Exception as exc:  # noqa: BLE001 - verification must never raise
                logger.warning("Could not verify whether %s is still live: %s",
                               external_id, exc)

        if alive is False:
            logger.info("Ledger entry for %s refers to a post that is no longer on the "
                        "%s grid (deleted or archived) — allowing this content to be "
                        "published again", external_id,
                        account.handle or account.external_id)
            publish_ledger.forget(account, store, entry.get("fp", ""))
            continue                    # another item may also be a duplicate
        return index, entry, alive is True


async def perform_publish(state: dict, caption: str, asset_path: str = "",
                          media_kind: str = "auto", asset_paths: list[str] | None = None,
                          placement: str = "feed", *, shorten_first: bool = False) -> dict:
    """Mode-gated publish logic (extracted from the tool so it is unit-testable).

    Reads ``account`` / ``instruction`` / ``store`` / ``run`` from ``state``,
    enforces the instruction's publish mode, and records the outcome on
    ``state["result"]``.

    ``shorten_first`` (the agent's publish tool) hands an over-long caption back
    ONCE for the model to rewrite, since it writes a better short caption than a
    cut does. Every other path, and a second over-long attempt, is trimmed here.
    """
    account = state["account"]
    instruction = state["instruction"]
    store = state["store"]
    run = state["run"]
    mode: PublishMode = instruction.publish_mode

    # One asset or many (a carousel). asset_path stays the primary, for previews.
    paths = [p for p in (asset_paths or []) if p] or ([asset_path] if asset_path else [])
    asset_path = paths[0] if paths else ""
    placement = (placement or "feed").lower()
    kind = media_kind if media_kind != "auto" else kind_from_path(asset_path)
    logger.info("Publish requested: mode=%s platform=%s kind=%s placement=%s items=%d "
                "caption=%d chars asset=%s", mode.value, account.platform.value, kind,
                placement, len(paths), len(caption or ""), asset_path or "(none)")

    # Capability check against the target platform.
    from ..platforms.registry import get_platform  # lazy

    platform = get_platform(account.platform)
    caps = platform.capabilities_for(account)   # an X Premium account posts 25,000 chars
    if kind == "video" and not caps.supports_video:
        return {"error": "unsupported_media", "message": f"{account.platform.value} can't post video."}
    if kind == "image" and not caps.supports_image:
        return {"error": "unsupported_media", "message": f"{account.platform.value} can't post a standalone image."}
    if kind == "text" and not caps.supports_text:
        return {"error": "unsupported_media",
                "message": f"{account.platform.value} requires media; generate a "
                           f"{'video' if caps.supports_video else 'image'} first."}
    if len(paths) > 1 and not caps.supports_carousel:
        return {"error": "unsupported_placement",
                "message": f"{account.platform.value} cannot post several items in one post; "
                           f"publish one asset, or one post per item."}
    if len(paths) > caps.max_carousel_items:
        return {"error": "too_many_items",
                "message": f"{account.platform.value} allows at most "
                           f"{caps.max_carousel_items} items per post; you passed {len(paths)}."}
    if placement == "story" and not caps.supports_stories:
        return {"error": "unsupported_placement",
                "message": f"{account.platform.value} has no stories placement."}
    if placement not in {"feed", "story", "reel"}:
        return {"error": "unknown_placement",
                "message": f"placement must be feed, story or reel — got {placement!r}."}

    # Declaring media_kind="image" proves nothing — the file has to be there. This
    # used to fall through to the platform, which failed with a generic "needs a
    # media asset" that gave the agent nothing to act on.
    wanted = "video" if caps.supports_video and not caps.supports_image else (
        "image or video" if caps.supports_image else "media")
    if kind != "text" and not paths:
        return {"error": "no_media_attached",
                "message": (f"You asked to publish {kind} but attached no file. Call "
                            f"generate_{'video' if kind == 'video' else 'image'} (or save_media) "
                            f"in THIS run, then pass the asset_path it returns — media from a "
                            f"previous run is not available here.")}
    if not paths and not caps.supports_text:
        return {"error": "no_media_attached",
                "message": (f"{account.platform.value} cannot post without {wanted}. Produce it "
                            f"in this run and pass its asset_path.")}
    missing = [p for p in paths if not asset_exists(p)]
    if missing:
        return {"error": "asset_missing",
                "message": (f"{len(missing)} of {len(paths)} asset(s) do not exist: "
                            f"{', '.join(m.rsplit('/', 1)[-1] for m in missing[:3])}. Media is not "
                            f"carried over between runs — generate it again in this run rather "
                            f"than reusing a path you remember.")}

    # Refuse to post the agent's own error message. Checked on the RAW caption,
    # before the AI disclosure is appended.
    offending = meta_caption_reason(caption) if settings.publish_content_guard else ""
    if offending:
        logger.error("Refusing to publish a caption about the run's own failure "
                     "(matched %r). Caption: %s", offending, (caption or "")[:200])
        return {
            "error": "caption_describes_a_failure",
            "message": (f"This caption talks about the run itself ({offending!r}). That is not "
                        "a post — call report_failure to end the run instead, with the "
                        "diagnosis in its details. If you DO have real content that satisfies "
                        "the brief, rewrite the caption to be about that content only. If "
                        "the matched words are a character's line from the source, do NOT "
                        "reword them: keep them word for word and mark them as dialogue, on "
                        "their own `Name: line` or inside quotation marks."),
        }

    # Convert the image locally if this platform won't accept it as-is. Done
    # here (before staging) so the preview, the approval queue and the live post
    # all reference the SAME converted file.
    # Every image in the post needs converting, not just the first.
    paths = [_normalize_image_for(p, caps, account.platform.value, placement)
             if kind_from_path(p) == "image" else p for p in paths]
    asset_path = paths[0] if paths else ""

    # AI-content disclosure, applied HERE so it reaches every path — the dry-run
    # preview and the approval queue show exactly what would be posted, and the
    # model cannot skip it. See aismm/disclosure.py for the legal/platform basis.
    #
    # On a platform that threads, `caption_limit` bounds ONE post, not the post;
    # trimming to it here would cut the caption to 280 before X ever got the
    # chance to split it. The real budget is the whole thread.
    caption_budget = caps.caption_limit
    if caps.supports_threads and caps.max_thread_posts > 1:
        caption_budget = caps.caption_limit * caps.max_thread_posts

    # The hard limit. Nothing else enforces it: the only trim lived inside the AI
    # disclosure, which is off by default, so a 2,311-character caption went
    # straight to Instagram and came back "Caption Too Long". Room is kept for the
    # label (when it is on), so the label is never the thing that gets cut.
    label_room = captions.units(disclosure.apply_to_caption(
        "x", caption_limit=None, instruction=instruction)) - 1
    room = max(caption_budget - label_room, 0)
    length = captions.units((caption or "").strip())
    if room and length > room:
        if shorten_first and not state.get("caption_shorten_asked"):
            state["caption_shorten_asked"] = True
            logger.warning("Caption is %d characters, over the %d limit: handed back to the "
                           "agent to shorten", length, room)
            return {
                "error": "caption_too_long",
                "message": (f"The caption is {length} characters and "
                            f"{account.platform.value} allows {room} (hashtags, emoji and "
                            f"line breaks all count; an emoji counts as 2). Nothing was "
                            f"posted. Rewrite it to at most {captions.aim(room)} characters "
                            f"and call publish again with the same media. If it is still "
                            f"too long it will be cut automatically at a sentence break."),
            }
        caption, note = captions.fit(caption, room)
        logger.warning("Caption trimmed before publishing: %s", note)
        run.log = (run.log + f"\nCAPTION TRIMMED: {note}.").strip()
        state["caption_note"] = note
    caption = disclosure.apply_to_caption(caption, caption_limit=caption_budget,
                                          instruction=instruction)

    run.caption = caption
    run.asset_path = asset_path
    # The whole set, so a failed publish can be sent again exactly as it was —
    # without re-running the agent and paying for fresh media to fix, say, a
    # billing error. See orchestrator.republish_run.
    run.set_asset_paths(paths)
    run.placement = placement
    staged = StagedPost(
        instruction_id=instruction.id, account_id=account.id, run_id=run.id,
        workspace_id=instruction.workspace_id,
        caption=caption, asset_path=asset_path, media_kind=kind, placement=placement,
    )
    staged.set_asset_paths(paths)

    # --- dry-run: preview only -------------------------------------------- #
    if mode == PublishMode.dry_run:
        staged.status = StagedStatus.preview
        store.add_staged(staged)
        run.status = RunStatus.staged
        run.log = (run.log + f"\nDRY-RUN staged {kind} post.").strip()
        store.update_run(run)
        state["result"] = {"mode": "dry_run", "staged_id": staged.id, "kind": kind}
        state["position_may_advance"] = True
        return {"status": "staged", "mode": "dry_run", "staged_id": staged.id,
                "message": "Prepared a dry-run preview. Nothing was published; see the dashboard."}

    # --- approval: queue for a human click -------------------------------- #
    if mode == PublishMode.approval:
        staged.status = StagedStatus.pending_approval
        store.add_staged(staged)
        run.status = RunStatus.staged
        run.log = (run.log + f"\nQueued {kind} post for approval.").strip()
        store.update_run(run)
        state["result"] = {"mode": "approval", "staged_id": staged.id, "kind": kind}
        state["position_may_advance"] = True
        return {"status": "pending_approval", "mode": "approval", "staged_id": staged.id,
                "message": "Queued for approval. It publishes when approved in the dashboard."}

    # --- live: publish now ------------------------------------------------ #
    # Refuse a re-post of content this account already published. The agent is
    # supposed to know from its memory, but the memory is model-written prose and
    # a run that published then failed to record it made the next run post the
    # same panel twice. This is the deterministic backstop.
    digests = publish_ledger.fingerprints(paths, placement)
    duplicate = await _confirm_duplicate(account, store, platform, digests)
    if duplicate and not duplicate[2] and not settings.publish_duplicate_guard_strict:
        # The ledger remembers posting this, but we could NOT confirm the post is
        # still on the account. Publishing is the better failure here: a duplicate
        # is two taps to delete, while wrongly skipping an item breaks the running
        # order of sequential content and the gap is not recoverable.
        index, entry = duplicate[0], duplicate[1]
        logger.warning("Ledger says item %d/%d was published (%s) but that could not be "
                       "confirmed against %s — publishing anyway. Set "
                       "PUBLISH_DUPLICATE_GUARD_STRICT=1 to refuse instead.",
                       index + 1, len(digests), entry.get("url") or entry.get("at", "?"),
                       account.handle or account.external_id)
        duplicate = None

    if duplicate:
        index, already, confirmed = duplicate
        which = (f"Item {index + 1} of {len(digests)} ({paths[index].rsplit('/', 1)[-1]})"
                 if len(digests) > 1 else "This exact media")
        if confirmed:
            message = (f"{which} is ALREADY live on "
                       f"{account.handle or account.platform.value} — posted "
                       f"{publish_ledger.describe_entry(already)}, and still on the account. "
                       f"Not posting it again — a carousel counts as a duplicate if ANY of "
                       f"its items was already posted. That item is DONE: call update_memory "
                       f"to record it as published and advance your position, then either "
                       f"publish only the items you have NOT posted before, or finish with "
                       f"skip_run if nothing new is left this run.")
        else:
            # Unverified. Do NOT tell the agent to advance — it may never have gone out.
            message = (f"{which} looks like something already published "
                       f"{publish_ledger.describe_entry(already)}, but that could not be "
                       f"confirmed against the account right now. Refusing to risk a "
                       f"duplicate. Do NOT advance your position — leave it where it is and "
                       f"finish with report_failure, so the next run retries this same item.")
        logger.warning("Refusing a duplicate publish for %s (item %d/%d, fingerprint %s, "
                       "first posted %s, still-live=%s)",
                       account.handle or account.external_id, index + 1, len(digests),
                       digests[index][:12], already.get("at", "?"),
                       "yes" if confirmed else "unverified")
        run.status = RunStatus.failed
        run.error = message
        run.log = (run.log + "\nREFUSED: duplicate of an already-published post.").strip()
        store.update_run(run)
        state["result"] = {"mode": "live", "error": message, "duplicate": True,
                           "url": already.get("url", "")}
        if confirmed:
            # Still live on the account, so that item IS done and the position
            # may move past it. An unverified hit must leave the position alone.
            state["position_may_advance"] = True
        return {"error": "already_published", "message": message,
                "published_at": already.get("at", ""), "url": already.get("url", "")}

    try:
        access_token = await tokens.valid_access_token(account, store)
        if not access_token:
            raise RuntimeError("account has no stored access token — reconnect it in the dashboard.")
        result = await platform.publish(
            access_token=access_token, account=account,
            caption=caption, asset_path=asset_path, media_kind=kind,
            instruction=instruction, asset_paths=paths, placement=placement,
        )
    except RateLimited as exc:
        # A volume refusal, not a content problem. Stop this account from trying
        # again on the next scheduled run — repeated attempts extend the block.
        # start() escalates on each strike, since a flat cooldown that keeps
        # expiring right before the next scheduled fire is not actually helping.
        held = cooldown.start(account, store, exc.retry_after_seconds,
                              reason=f"{account.platform.value} rate limit")
        advice = _schedule_advice(instruction)
        strikes = cooldown.strike_count(account)
        streak = (f" This is strike {strikes} — the cooldown doubles each time this "
                  f"recurs, capped at {cooldown.MAX_COOLDOWN_SECONDS // 3600}h."
                  if strikes > 1 else "")
        message = (f"{exc} — {account.platform.value} is refusing posts for volume reasons, "
                   f"not because of this content. Publishing is paused for "
                   f"{held // 60} minutes.{streak}{advice}")
        logger.error("Publish rate-limited: %s", message)
        run.status = RunStatus.failed
        run.error = message
        store.update_run(run)
        state["result"] = {"mode": "live", "error": message, "rate_limited": True}
        return {"error": "rate_limited", "message": message,
                "retry_after_minutes": held // 60}
    except Exception as exc:  # noqa: BLE001
        logger.exception("Live publish failed for %s (platform=%s, media=%s, assets=%d)",
                         account.handle or account.external_id, account.platform.value,
                         kind, len(paths))
        run.status = RunStatus.failed
        run.error = str(exc)
        store.update_run(run)
        state["result"] = {"mode": "live", "error": str(exc)}
        return {"error": "publish_failed", "message": str(exc)}

    # Record the outcome in CODE, before returning to the agent. The agent is told
    # to write its memory after publish returns; when it doesn't, this is still
    # what stops the next run from posting the same thing again.
    publish_ledger.record(account, store, digests, url=result.url,
                          external_id=result.external_id, instruction_id=instruction.id)

    # Per-platform bookkeeping that only makes sense once the post is live (X
    # advances its community rotation here). Never fatal: the post already went
    # out, and losing the run over a counter would be absurd.
    try:
        platform.after_publish(account=account, store=store, result=result,
                               instruction=instruction)
    except Exception as exc:  # noqa: BLE001
        logger.warning("after_publish bookkeeping failed for %s: %s",
                       account.platform.value, exc)

    # The post landed, but Instagram had answered media_publish with a rate-limit
    # error — the app IS being throttled even though this one got through. Back off
    # anyway, or the next scheduled run knocks again and Meta extends the block.
    reconciled = bool((result.raw or {}).get("reconciled"))
    publish_error = (result.raw or {}).get("publish_error", "")
    # A platform may accept a post and quietly change something about it — YouTube
    # locks an unaudited project's uploads to private however they were requested.
    # Reporting a clean "published" over that is the worst outcome, so whatever
    # the platform wants the operator to know rides here onto the run and the
    # agent's result.
    notice = str((result.raw or {}).get("notice") or "").strip()
    if reconciled:
        logger.warning("Publish reconciled for %s: Instagram errored (%s) but the post is live "
                       "at %s", account.handle or account.external_id, publish_error, result.url)
        # No strike: the post LANDED. Counting these escalated an account that was
        # publishing fine from 60 to 240 minutes over four consecutive successes.
        cooldown.start(account, store, RECONCILED_COOLDOWN_SECONDS, escalate=False,
                       reason="published, but Instagram reported a rate limit")
    else:
        # A genuinely clean publish — no rate-limit signal at all — is what tells
        # us the block has actually lifted, not just that the cooldown expired.
        # Reset the strike streak so a later isolated refusal starts back at the
        # base cooldown instead of picking up where an old streak left off.
        cooldown.clear(account, store)

    staged.status = StagedStatus.published
    staged.external_url = result.url
    store.add_staged(staged)
    run.status = RunStatus.published
    run.external_url = result.url
    # The platform's own post id — what the performance feedback loop later polls
    # fetch_post_metrics with. external_url is for a human; this is for the API.
    run.external_id = result.external_id
    run.log = (run.log + f"\nPublished {kind} post: {result.url}"
               + (f"\nRECONCILED: Instagram reported an error ({publish_error}) but the post "
                  f"is live. Publishing paused so the next run does not knock again."
                  if reconciled else "")
               + (f"\nNOTE: {notice}" if notice else "")).strip()
    store.update_run(run)
    state["result"] = {"mode": "live", "url": result.url, "kind": kind,
                       **({"reconciled": True} if reconciled else {})}
    state["position_may_advance"] = True
    return {"status": "published", "mode": "live", "url": result.url,
            **({"note": f"Instagram reported {publish_error!r} but the post IS live."}
               if reconciled else {}),
            **({"notice": notice} if notice else {}),
            "reminder": ("This IS published and recorded. Call update_memory now to advance "
                         "your position past this item so the next run does not repeat it.")}


def _make_publish(state: dict):
    @function_tool
    async def publish(caption: str, asset_path: str = "", media_kind: str = "auto",
                      asset_paths: list[str] | None = None, placement: str = "feed") -> dict:
        """Publish (or stage) the finished post to the account this run targets.

        Call this exactly once, at the end, with the final caption and (optionally)
        an ``asset_path`` returned by ``generate_video`` / ``generate_image``.

        Args:
            caption: The post text / caption / title+description. Instagram
                stories carry no caption — put the words in the image instead.
            asset_path: Path to a generated media asset, or "" for a text-only post.
            media_kind: "auto" (infer from asset), or "text"/"image"/"video".
            asset_paths: Several files for one post (a carousel), in order.
            placement: "feed" (default), "story", or "reel". A story image should
                be 9:16 — pass the right shape and it is kept; a feed image is
                padded to 4:5 instead.

        NO SOUNDTRACK. There is no way to attach a track from Instagram's music
        library through the API — it has no parameter for it. Audio can only
        reach a post by already being IN the video file, which is what
        generate_video / create_video_sequence produce. Never tell a caption that
        a song was added.

        Returns a status dict. The publish mode (dry-run / approval / live) is set
        on the instruction and enforced here — you do not control it.
        """
        spoiled = state.get("bad_speech", set()) & {asset_path, *(asset_paths or [])}
        if spoiled:
            # In code, because the agent cannot hear it and a warning is easy to read past.
            return {"error": "wrong_speech",
                    "message": "Nothing was published: this video was listened to and somebody in "
                               "it says words you did not write. Make it again the way its "
                               "`speech_warning` says and publish the new file. If that does not "
                               "work either, call report_failure."}
        result = await perform_publish(state, caption, asset_path, media_kind,
                                       asset_paths=asset_paths, placement=placement,
                                       shorten_first=True)
        if state.get("caption_note") and isinstance(result, dict):
            result["caption_note"] = state["caption_note"]
        return result

    return publish


register_tool("publish", _make_publish)

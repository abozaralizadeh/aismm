"""Instagram-specific tools: read the account, engage, check the quota.

Publishing goes through the one gated ``publish`` tool (carousels and stories
included — see ``publish``'s ``asset_paths`` / ``placement``). Everything *else*
Instagram offers lives here, because an account manager does more than post:

* ``instagram_recent_posts``  — what is already on the feed, with captions and
  counts. Stops the agent repeating a post, and gives it its own back catalogue
  as context.
* ``instagram_save_post_images``: saves the pictures of chosen posts as assets. It takes
  post ids, not URLs: the signed URLs are ~550 characters and a model mistypes them.
* ``instagram_comments`` / ``instagram_reply_to_comment`` /
  ``instagram_moderate_comment`` — read and answer the audience; hide or delete
  abuse.
* ``instagram_insights`` — how a post or the account performed, so the brief
  "post what works" has something to work from.
* ``instagram_publishing_limit`` — how much of the rolling 24h quota is left.
  Worth checking BEFORE spending a video clip on a post that cannot go out for
  another twenty hours.
* ``instagram_profile`` — follower/media counts and the bio.
* ``instagram_mentions`` — posts that tagged this account.

Every factory returns ``None`` unless the run targets an Instagram account, so a
TikTok run is not handed nine irrelevant tools. Reads are cheap; the write tools
(reply, moderate) act on the real account immediately and are **not** gated by
``publish_mode`` — that gate is about posting. The prompt tells the agent to
reply in the account's voice and never to argue with users.
"""
from __future__ import annotations

import logging

from agents import function_tool

from .. import engagement, engagement_ledger, tokens
from ..models import PlatformName
from ..platforms import instagram
from .registry import register_tool

logger = logging.getLogger("aismm.tools.instagram")

MAX_POST_IMAGES = 20                # one download each


async def _instagram_context(state: dict):
    """Return ``(platform, account, token)`` for an Instagram run, else ``None``."""
    account = state.get("account")
    if account is None or account.platform is not PlatformName.instagram:
        return None
    from ..platforms.registry import get_platform  # lazy

    token = await tokens.valid_access_token(account, state["store"])
    if not token:
        return None
    return get_platform(PlatformName.instagram), account, token


def _guard(state: dict):
    """Factory helper: only build these tools for an Instagram run."""
    account = state.get("account")
    return account is not None and account.platform is PlatformName.instagram


async def _with_context(state: dict, call):
    context = await _instagram_context(state)
    if context is None:
        return {"error": "not_available",
                "message": "This run does not target a connected Instagram account."}
    platform, account, token = context
    try:
        return await call(platform, account, token)
    except Exception as exc:  # noqa: BLE001 - report, never kill the run
        logger.warning("Instagram tool failed: %s", exc)
        return {"error": "instagram_api_error", "message": str(exc)}


def _make_recent_posts(state: dict):
    if not _guard(state):
        return None

    @function_tool
    async def instagram_recent_posts(limit: int = 25) -> dict:
        """List this account's recent Instagram posts, with captions and counts.

        Use it to see what has already been published before choosing a topic —
        the fastest way to avoid repeating yourself — and to learn the account's
        established voice from its own back catalogue.

        Args:
            limit: How many posts to return, newest first. Pages automatically,
                so ask for as many as the job needs — up to 500. Walking back to
                the start of a story arc usually needs far more than the default.
        """
        async def call(platform, account, token):
            posts = await platform.list_media(token, account, limit=limit)
            return {"count": len(posts), "posts": [
                {"id": p.get("id"), "caption": (p.get("caption") or "")[:600],
                 "type": p.get("media_product_type") or p.get("media_type"),
                 "permalink": p.get("permalink"), "posted_at": p.get("timestamp"),
                 "likes": p.get("like_count"), "comments": p.get("comments_count")}
                for p in posts]}

        return await _with_context(state, call)

    return instagram_recent_posts


async def save_post_images(state: dict, platform, token: str, pictures: list[str]) -> dict:
    """Download chosen pictures of own posts (``"<post id>"`` or ``"<post id>:<n>"``)."""
    from .browse_tool import perform_save_media  # lazy: pulls in the browser module

    wanted = list(dict.fromkeys(p.strip() for p in pictures if (p or "").strip()))
    posts: dict[str, dict] = {}
    saved: list[dict] = []
    for item in wanted[:MAX_POST_IMAGES]:
        post_id, _, number = item.partition(":")
        try:
            position = int(number or 1)
            if post_id not in posts:
                posts[post_id] = await platform.media_images(token, post_id)
        except instagram.RateLimited:
            raise
        except Exception as exc:  # noqa: BLE001 - one bad id must not lose the rest
            saved.append({"picture": item, "error": str(exc)})
            continue
        images = posts[post_id]["images"]
        entry = {"picture": item, "pictures_in_post": len(images)}
        if not 1 <= position <= len(images):
            entry["error"] = f"this post has {len(images)} picture(s), there is no number {position}"
        else:
            result = await perform_save_media(state, images[position - 1])
            if result.get("asset_path"):
                entry["asset_path"] = result["asset_path"]
            else:
                entry["error"] = result.get("message") or result.get("error")
        saved.append(entry)
    result = {"pictures": saved,
              "asset_paths": [s["asset_path"] for s in saved if s.get("asset_path")]}
    if len(wanted) > MAX_POST_IMAGES:
        result["not_saved"] = wanted[MAX_POST_IMAGES:]
    return result


def _make_save_post_images(state: dict):
    if not _guard(state):
        return None

    @function_tool
    async def instagram_save_post_images(pictures: list[str]) -> dict:
        """Save pictures from this account's own posts, to reuse them in a new post or video.

        Use this instead of opening instagram.com in the browser, which shows previews
        and not the files.

        Args:
            pictures: Which pictures, in the order you want them back: the ``id`` of a post
                from ``instagram_recent_posts`` for its first picture, or "id:2" for the
                second picture of a carousel, "id:3" for the third. At most 20 per call.

        Returns ``asset_paths`` in your order, ready for the generators and ``publish``,
        and per picture its ``asset_path`` or ``error``.
        """
        async def call(platform, account, token):
            return await save_post_images(state, platform, token, pictures)

        return await _with_context(state, call)

    return instagram_save_post_images


def _make_comments(state: dict):
    if not _guard(state):
        return None

    @function_tool
    async def instagram_comments(media_id: str, limit: int = 25) -> dict:
        """Read the comments on one of this account's posts, with their replies.

        Args:
            media_id: A post id from ``instagram_recent_posts``.
            limit: How many comments to return (1–100).
        """
        async def call(platform, account, token):
            comments = await platform.list_comments(token, media_id, limit=limit)
            return {"media_id": media_id, "count": len(comments), "comments": [
                {"id": c.get("id"), "text": c.get("text"), "from": c.get("username"),
                 "at": c.get("timestamp"), "likes": c.get("like_count"),
                 "hidden": c.get("hidden"),
                 # True once this account has already replied — skip these, do not
                 # answer the same comment twice across scheduled engagement runs.
                 "already_answered": engagement_ledger.answered(account, "comment", c.get("id")),
                 "replies": [{"id": r.get("id"), "text": r.get("text"),
                              "from": r.get("username")}
                             for r in (c.get("replies", {}) or {}).get("data", [])]}
                for c in comments]}

        return await _with_context(state, call)

    return instagram_comments


def _make_recent_comments(state: dict):
    if not _guard(state):
        return None

    @function_tool
    async def instagram_recent_comments(posts: int = 12, per_post: int = 25) -> dict:
        """Sweep comments across this account's recent posts AND reels in ONE call.

        On Instagram, comments belong to a specific post — ``instagram_comments``
        reads ONE ``media_id`` at a time. An engagement run must answer the new
        comments on EVERY recent post and reel, not just the latest one, so this
        walks the recent media for you and returns all their comments together,
        each tagged with the post it is on. Reply to every item that is not
        ``already_answered`` this run — do not stop after the first post.

        Args:
            posts: How many recent media (posts + reels) to scan, newest first.
            per_post: How many comments to read per post (1–100).
        """
        async def call(platform, account, token):
            media = await platform.list_media(token, account, limit=max(1, min(posts, 50)))
            items: list[dict] = []
            for m in media:
                media_id = m.get("id")
                if not media_id:
                    continue
                try:
                    comments = await platform.list_comments(
                        token, media_id, limit=max(1, min(per_post, 100)))
                except Exception as exc:  # noqa: BLE001 - one post failing must not lose the rest
                    logger.warning("Comments unavailable for media %s: %s", media_id, exc)
                    continue
                for c in comments:
                    items.append({
                        "id": c.get("id"), "text": c.get("text"), "from": c.get("username"),
                        "at": c.get("timestamp"), "likes": c.get("like_count"),
                        "hidden": c.get("hidden"),
                        "media_id": media_id,
                        "media_type": m.get("media_product_type") or m.get("media_type"),
                        "media_permalink": m.get("permalink"),
                        "already_answered": engagement_ledger.answered(
                            account, "comment", c.get("id")),
                    })
            pending = [i for i in items if not i["already_answered"]]
            return {"scanned_media": len(media), "count": len(items),
                    "pending": len(pending), "comments": items}

        return await _with_context(state, call)

    return instagram_recent_comments


def _make_reply(state: dict):
    if not _guard(state):
        return None

    @function_tool
    async def instagram_reply_to_comment(comment_id: str, message: str,
                                         comment_excerpt: str = "") -> dict:
        """Reply publicly to a comment, in the account's voice.

        The reply goes out through the instruction's publish mode, exactly like a
        post: in ``dry_run`` it is staged as a preview, in ``approval`` it is
        queued for a human to approve, and only in ``live`` is it sent now. A
        result of "staged"/"pending_approval" means it did its job — do not try to
        send it another way. Be helpful and brief, stay on-brief, never argue, and
        do not promise anything on the brand's behalf. If a comment is abusive or
        spam, use ``instagram_moderate_comment`` instead of replying.

        A comment already answered (or already queued) comes back "skipped" — move
        on, do not answer it twice.

        Args:
            comment_id: From ``instagram_comments``.
            message: The reply text.
            comment_excerpt: The comment you are answering, so a human reviewing the
                queue can see what the reply responds to.
        """
        if not _guard(state):
            return {"error": "not_available",
                    "message": "This run does not target a connected Instagram account."}
        return await engagement.perform_reply(
            state, target_type="comment", target_id=comment_id, text=message,
            target_excerpt=comment_excerpt)

    return instagram_reply_to_comment


def _make_dms(state: dict):
    if not _guard(state):
        return None

    @function_tool
    async def instagram_dms(limit: int = 25) -> dict:
        """Recent INBOUND direct messages to this account — private messages to answer.

        The private counterpart of ``instagram_recent_comments``: read new DMs and
        answer the ones that need it with ``instagram_reply_to_dm``. Each item
        carries the ``id`` (the message id — pass it back as ``message_id``),
        ``conversation_id`` (the sender's id — pass it back as ``recipient_id`` so
        the reply reaches them), ``sender`` and ``text``. Items flagged
        ``already_answered`` have been handled — skip them. Needs the
        ``instagram_manage_messages`` scope (App Review); an account connected
        before it was granted must be reconnected. Best-effort: an empty list can
        mean "no new DMs" or "the scope is missing".

        Reads EVERY conversation, not just the busy ones: each thread's latest
        inbound message is always included, so a question someone asked weeks ago
        and never got an answer to is still here. Work through the whole list —
        an old unanswered DM is the one most worth answering.

        Each item carries ``age_hours`` and ``can_reply``. Instagram refuses an
        automated reply more than 24 hours after the person's last message, so a
        ``can_reply=false`` item CANNOT be answered by you: mention it in your
        finish_engagement summary so a human can answer it in the app, and do not
        try to send it.

        Two things Instagram never returns, so do not report the inbox as empty
        on their account: a Requests-folder thread inactive for over 30 days is
        invisible to the API (a DM from someone who does not follow the account
        starts in Requests, until it is accepted in the app), and only the 20 most
        recent messages of any one conversation carry detail.

        **A ``visibility`` block in the result means what you got is a SUBSET.**
        Unless the app has Advanced Access to ``instagram_manage_messages``,
        Instagram only returns conversations with people who hold a role in the
        Meta app and silently hides every other one — a full inbox comes back as
        one or two threads. When that block is present, never say the inbox was
        empty or that every DM has been handled: say you answered what was
        visible and that others may be hidden.

        Args:
            limit: How many CONVERSATIONS to scan (1–200), newest activity first.
                Not a message count: every scanned conversation contributes its
                latest inbound message, plus recent context from busy threads.
        """
        async def call(platform, account, token):
            dms = await platform.list_dms(token, account, limit=limit)
            for d in dms:
                d["already_answered"] = engagement_ledger.answered(
                    account, "dm", d.get("id"))
            engagement.note_read(
                state, "instagram_dms",
                unanswered=sum(1 for d in dms
                               if not d.get("already_answered") and d.get("can_reply", True)))
            logger.info("Instagram DMs read for %s: %d inbound message(s), %d unanswered",
                        account.handle or account.external_id, len(dms),
                        sum(1 for d in dms if not d.get("already_answered")))
            view = {"count": len(dms), "dms": dms}
            # A short list is not evidence of a quiet inbox: under Standard Access
            # Graph hides every conversation with someone who has no role in the
            # app. Recorded in CODE, like the X community blind spot, because the
            # run summary is prose the model writes about itself.
            if instagram.dm_visibility_is_partial(account):
                engagement.note_unreadable(
                    state, instagram.DM_STANDARD_ACCESS_BLIND_SPOT)
                view["visibility"] = {
                    "partial": True,
                    "reason": ("The Meta app has Standard Access to "
                               "instagram_manage_messages, so Instagram returns ONLY "
                               "conversations with people who hold a role in the app "
                               "and hides the rest. What you see may be a small "
                               "fraction of the real inbox."),
                    "say_so": ("Answer what is here, then say in your summary that "
                               "other DMs may be hidden. Do NOT report the inbox as "
                               "empty or as fully handled."),
                }
            return view

        return await _with_context(state, call)

    return instagram_dms


def _make_reply_to_dm(state: dict):
    if not _guard(state):
        return None

    @function_tool
    async def instagram_reply_to_dm(message_id: str, recipient_id: str, message: str,
                                    dm_excerpt: str = "") -> dict:
        """Answer a direct message, in the account's voice.

        The reply goes out through the instruction's publish mode, exactly like a
        comment reply: ``dry_run`` stages a preview, ``approval`` queues it for a
        human, only ``live`` sends it now. A DM already answered (or already queued)
        comes back "skipped" — move on. Instagram only lets you message someone who
        messaged you first, within its standard window, so only ever answer an
        inbound DM — never send an unsolicited one. Be helpful and brief; never
        promise anything on the brand's behalf.

        Args:
            message_id: The inbound message's ``id`` (from ``instagram_dms``) — what
                is deduped so the same DM is never answered twice.
            recipient_id: The message's ``conversation_id`` (from ``instagram_dms``)
                — the person the reply is delivered to.
            message: The reply text.
            dm_excerpt: The DM you are answering, shown to a human reviewing the queue.
        """
        if not _guard(state):
            return {"error": "not_available",
                    "message": "This run does not target a connected Instagram account."}
        return await engagement.perform_reply(
            state, target_type="dm", target_id=message_id, text=message,
            reply_to=recipient_id, target_excerpt=dm_excerpt)

    return instagram_reply_to_dm


def _make_moderate(state: dict):
    if not _guard(state):
        return None

    @function_tool
    async def instagram_moderate_comment(comment_id: str, action: str = "hide") -> dict:
        """Hide, unhide, or delete a comment on this account's post.

        Prefer "hide" — it removes the comment from public view without
        destroying it, so a human can review the decision. "delete" is
        irreversible; use it only for content the brief clearly forbids.

        Args:
            comment_id: From ``instagram_comments``.
            action: "hide", "unhide", or "delete".
        """
        async def call(platform, account, token):
            verb = (action or "hide").lower()
            if verb == "delete":
                await platform.delete_comment(token, comment_id)
            elif verb in {"hide", "unhide"}:
                await platform.set_comment_hidden(token, comment_id, hidden=verb == "hide")
            else:
                return {"error": "bad_action",
                        "message": f"{action!r} is not one of hide / unhide / delete."}
            logger.info("Moderated Instagram comment %s: %s", comment_id, verb)
            return {"status": verb, "comment_id": comment_id}

        return await _with_context(state, call)

    return instagram_moderate_comment


def _make_insights(state: dict):
    if not _guard(state):
        return None

    @function_tool
    async def instagram_insights(media_id: str = "", metrics: str = "") -> dict:
        """How a post — or the account — performed.

        Pass a ``media_id`` for one post's metrics, or omit it for account-level
        metrics. Use this to ground "post more of what works" in actual numbers
        rather than a guess.

        Args:
            media_id: Post id from ``instagram_recent_posts``; empty for the account.
            metrics: Optional comma-separated override. Meta retires metric names
                periodically (``impressions`` and ``profile_views`` among them),
                so if a name is rejected the error names it — pick another.
        """
        async def call(platform, account, token):
            if media_id:
                rows = await platform.media_insights(token, media_id, metrics)
            else:
                rows = await platform.account_insights(token, account, metrics=metrics)
            return {"scope": "media" if media_id else "account", "metrics": [
                {"name": row.get("name"),
                 "value": (row.get("total_value") or {}).get("value")
                 if row.get("total_value") else
                 (row.get("values") or [{}])[-1].get("value")}  # newest day
                for row in rows]}

        return await _with_context(state, call)

    return instagram_insights


def _make_publishing_limit(state: dict):
    if not _guard(state):
        return None

    @function_tool
    async def instagram_publishing_limit() -> dict:
        """How much of Instagram's rolling 24-hour publishing quota is left.

        Check this BEFORE generating expensive media if you suspect the account
        has been busy: Instagram caps API-published posts per 24 hours (a carousel
        counts as one), and a container you cannot publish is wasted work. If the
        quota is exhausted, finish with ``report_failure`` rather than posting.
        """
        async def call(platform, account, token):
            limit = await platform.publishing_limit(token, account)
            used = limit.get("quota_usage")
            config = limit.get("config") or {}
            total = config.get("quota_total")
            remaining = (total - used) if isinstance(total, int) and isinstance(used, int) else None
            return {"used": used, "quota_total": total, "remaining": remaining,
                    "window_hours": config.get("quota_duration", 86400) // 3600
                    if isinstance(config.get("quota_duration"), int) else 24}

        return await _with_context(state, call)

    return instagram_publishing_limit


def _make_profile(state: dict):
    if not _guard(state):
        return None

    @function_tool
    async def instagram_profile() -> dict:
        """This account's username, bio, follower/following and post counts."""
        async def call(platform, account, token):
            profile = await platform.account_profile(token, account)
            return {k: profile.get(k) for k in
                    ("username", "name", "biography", "followers_count",
                     "follows_count", "media_count")}

        return await _with_context(state, call)

    return instagram_profile


def _make_mentions(state: dict):
    if not _guard(state):
        return None

    @function_tool
    async def instagram_mentions(limit: int = 10) -> dict:
        """Posts by others that tagged this account — worth engaging with.

        Args:
            limit: How many to return (1–50).
        """
        async def call(platform, account, token):
            tagged = await platform.list_mentions(token, account, limit=limit)
            return {"count": len(tagged), "posts": [
                {"id": p.get("id"), "caption": (p.get("caption") or "")[:400],
                 "permalink": p.get("permalink"), "at": p.get("timestamp")}
                for p in tagged]}

        return await _with_context(state, call)

    return instagram_mentions


register_tool("instagram_recent_posts", _make_recent_posts)
register_tool("instagram_save_post_images", _make_save_post_images)
register_tool("instagram_comments", _make_comments)
register_tool("instagram_recent_comments", _make_recent_comments)
register_tool("instagram_reply_to_comment", _make_reply)
register_tool("instagram_dms", _make_dms)
register_tool("instagram_reply_to_dm", _make_reply_to_dm)
register_tool("instagram_moderate_comment", _make_moderate)
register_tool("instagram_insights", _make_insights)
register_tool("instagram_publishing_limit", _make_publishing_limit)
register_tool("instagram_profile", _make_profile)
register_tool("instagram_mentions", _make_mentions)

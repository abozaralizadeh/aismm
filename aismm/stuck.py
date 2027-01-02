"""Stop retrying an instruction that keeps failing for the same reason.

Comicbook failed 36 times in six days, every four hours, each run saying in
slightly different words that panel 6 of 2026-10-07 had no image. Nothing about
the next run could be different from the last one, so every retry cost a model
run, a browser and a log entry, and nobody was told.

So the orchestrator records each finished run here. ``STREAK`` failures in a row
whose reasons say the same thing (word overlap, because the agent never words a
failure the same way twice) mark the (instruction, account) pair as STUCK:

* one ERROR line goes to the service log ("NEEDS ATTENTION"), once per streak,
  and the dashboard shows the instruction as needing attention. The app has no
  other notification channel, and a paid one or a new account is not wanted;
* later scheduled fires are SKIPPED, except one probe every ``PROBE_SECONDS``,
  so a cause that clears by itself (a page fixed at the source) is noticed
  within a day without anyone touching anything;
* it resumes on its own: any run that does not fail ends the streak, and so does
  an operator edit of the brief or the note (the fingerprint below), which is
  the usual fix. "Run now" and a retry always run, because a human is asking.

The streak lives in ``account.meta`` under the instruction's id, like the publish
cooldown and the ledger: no schema change, and both store backends keep it.
"""
from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from datetime import datetime, timedelta, timezone

logger = logging.getLogger("aismm.stuck")

META_KEY = "stuck_runs"
STREAK = 3
# Failures in a row whatever the reasons say. Word overlap cannot match an English reason
# with a Persian one, and the agent switches between them.
ANY_STREAK = 6
PROBE_SECONDS = 24 * 3600
# Two reasons with at least this share of their content words in common are the
# same failure told twice. Measured on the live runs: every pair of the 34 real
# "panel 6" reasons scores 0.46 or more, unrelated failures score lower. A miss
# is the costly mistake (it resets the count and the guard never fires), so the
# bar sits below both.
SAME_REASON = 0.35
# The agent rewords a failure every run; these are the swaps it actually makes.
_SYNONYMS = {
    "unavailable": "missing", "gone": "missing", "absent": "missing",
    "inaccessible": "missing", "publish": "post", "published": "post",
    "posted": "post", "create": "post", "assemble": "post", "complete": "post",
    "completed": "post", "make": "post", "panels": "panel", "images": "image",
    "picture": "image",
}
_REASON_CHARS = 400

_STOPWORDS = frozenset("""
a an and are as at be because been but by can cannot could did do does for from had
has have i if in into is it its no not of on or so still that the then this to was
were will with without yet would required original because cannot so
را از به در با که این آن برای هم یا اما پس شد شده نشد است نیست بود های می نمی بنابراین
il lo la gli le un una di da in con per che non del della dei è sono
""".split())


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse(value) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _words(text: str) -> set[str]:
    # Any alphabet: with a-z only, every Persian reason had no words at all, so nine of them
    # in a row never counted as the same failure. NFKC folds letter variants, int() digits.
    plain = unicodedata.normalize("NFKC", text or "").lower().replace("ي", "ی").replace("ك", "ک")
    words = (str(int(w)) if w.isdecimal() else _SYNONYMS.get(w, w)
             for w in re.findall(r"[^\W_]+", plain))
    return {w for w in words if w not in _STOPWORDS and (len(w) > 2 or w.isdigit())}


def same_reason(a: str, b: str) -> bool:
    """Whether two failure messages describe the same failure."""
    left, right = _words(a), _words(b)
    if not left or not right:
        return (a or "").strip() == (b or "").strip()
    return len(left & right) / len(left | right) >= SAME_REASON


def fingerprint(instruction, note: str = "") -> str:
    """What the OPERATOR controls: changing either is how a stuck run is usually fixed.

    The memory is left out on purpose: the agent rewrites it on every failed run.
    """
    text = f"{instruction.brief or ''}\n--note--\n{note or ''}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def entry(account, instruction_id: str) -> dict:
    return dict(((account.meta or {}).get(META_KEY) or {}).get(instruction_id) or {})


def _stuck(current: dict) -> bool:
    return (int(current.get("count") or 0) >= STREAK
            or int(current.get("failures") or 0) >= ANY_STREAK)


def is_stuck(account, instruction_id: str) -> bool:
    return _stuck(entry(account, instruction_id))


def _save(store, account, instruction_id: str, value: dict | None) -> None:
    fresh = store.get_account(account.id) or account   # never write back a stale meta
    meta = dict(fresh.meta or {})
    streaks = dict(meta.get(META_KEY) or {})
    if value is None:
        if instruction_id not in streaks:
            return
        streaks.pop(instruction_id)
    else:
        streaks[instruction_id] = value
    if streaks:
        meta[META_KEY] = streaks
    else:
        meta.pop(META_KEY, None)
    fresh.set_meta(meta)
    store.upsert_account(fresh)
    account.set_meta(meta)


def record(store, instruction, account, status: str, reason: str = "", *,
           note: str = "", now: datetime | None = None) -> dict:
    """Account for one FINISHED run. Returns the streak as it now stands ({} = none).

    Only a run that actually ran belongs here: a fire the orchestrator skipped
    (cooldown, lock, this guard) is not evidence either way.
    """
    try:
        status = getattr(status, "value", status)
        now = now or _now()
        current = entry(account, instruction.id)
        if status != "failed":
            if current:
                if is_stuck(account, instruction.id):
                    logger.warning("RESUMED: '%s' on %s ran cleanly (%s) after %d failures "
                                   "in a row. Back on its normal schedule.",
                                   instruction.name, _who(account), status,
                                   current.get("failures") or current.get("count", 0))
                _save(store, account, instruction.id, None)
            return {}

        reason = (reason or "").strip()[:_REASON_CHARS] or "no reason given"
        failures = int(current.get("failures") or current.get("count") or 0) + 1
        if current and same_reason(current.get("reason", ""), reason):
            current["count"] = int(current.get("count") or 0) + 1
            current["last_reason"] = reason
        else:
            current = {"count": 1, "reason": reason, "last_reason": reason,
                       "since": current.get("since") or now.isoformat(),
                       "alerted_at": current.get("alerted_at", "") if _stuck(current) else ""}
        current["failures"] = failures
        current["last_at"] = now.isoformat()
        current["fingerprint"] = fingerprint(instruction, note)
        if _stuck(current) and not current.get("alerted_at"):
            current["alerted_at"] = now.isoformat()
            logger.error(
                "NEEDS ATTENTION: '%s' on %s failed %d times in a row. Last reason: "
                "%s. Scheduled runs are now skipped except one try every %dh; it resumes "
                "by itself when a run succeeds or the brief or note is edited. Run now "
                "always runs.", instruction.name, _who(account), failures, reason,
                PROBE_SECONDS // 3600)
        _save(store, account, instruction.id, current)
        return current
    except Exception as exc:  # noqa: BLE001 - bookkeeping must never fail a run
        logger.warning("Could not record the run streak for '%s': %s",
                       getattr(instruction, "name", "?"), exc)
        return {}


def skip_reason(instruction, account, *, note: str = "", now: datetime | None = None) -> str:
    """Why a SCHEDULED fire should not run, or "" when it should."""
    current = entry(account, instruction.id)
    if not _stuck(current):
        return ""
    if current.get("fingerprint") and current["fingerprint"] != fingerprint(instruction, note):
        return ""                                    # the operator changed something: try it
    due = probe_at(account, instruction.id)
    if due is None or (now or _now()) >= due:
        return ""                                    # the daily probe
    return (f"failed {current.get('failures') or current.get('count')} times in a row "
            f"({current.get('last_reason') or current.get('reason')}); next try "
            f"{due.strftime('%Y-%m-%d %H:%M')} UTC")


def probe_at(account, instruction_id: str) -> datetime | None:
    last = _parse(entry(account, instruction_id).get("last_at"))
    return last + timedelta(seconds=PROBE_SECONDS) if last else None


def clear(store, account, instruction_id: str) -> bool:
    """Forget the streak (dashboard "Resume")."""
    if not entry(account, instruction_id):
        return False
    _save(store, account, instruction_id, None)
    return True


def attention(accounts, instruction_id: str) -> list[dict]:
    """The stuck accounts of one instruction, for the dashboard."""
    out = []
    for account in accounts:
        current = entry(account, instruction_id)
        if _stuck(current):
            out.append({"handle": _who(account), "account_id": account.id,
                        "count": current.get("failures") or current.get("count"),
                        "reason": current.get("last_reason") or current.get("reason", ""),
                        "since": _parse(current.get("since")),
                        "probe_at": probe_at(account, instruction_id)})
    return out


def _who(account) -> str:
    return account.handle or account.external_id or account.id

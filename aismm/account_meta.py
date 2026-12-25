"""Keeps an account's ``meta`` small enough to be saved, whatever is in it.

``Account.meta`` is one JSON string holding the platform's own bits (page id, X
communities), the cooldown, the stuck-run streaks and two ledgers that grow with
every post and every reply. Azure Table refuses a string property past 32,000
characters. Each ledger had its own entry COUNT limit and neither knew about the
other: 120 posts already took 29,600 characters on a busy account, so from then on
every reply fingerprint failed to save ("Could not record the reply fingerprint"),
and the next run could answer the same comment again. The reply ledger's own limit
of 300 entries would never have fitted even alone.

So the limit is on the SIZE of the whole thing and is applied in
``Account.set_meta``, the one door every writer goes through. Nothing is touched
while it fits. When it does not:

1. fields nothing reads back are dropped from the ledger entries;
2. entries past the ledgers' TTL go, since they no longer block anything;
3. the OLDEST entries go. Each ledger is entitled to half the room, and one that
   needs less leaves the rest to the other, so a busy posting history can no longer
   push the replies out (or the other way round).

The newest entries always survive, and those are the ones that stop a repeat.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone

logger = logging.getLogger("aismm.account_meta")

# Under AzureStore's MAX_PROPERTY_CHARS (32,000) with room to spare.
META_BUDGET_CHARS = 30_000

PUBLISHED_KEY = "published_fingerprints"
ANSWERED_KEY = "answered_targets"
# How long a ledger entry blocks a repeat. Past this it is dead weight.
LEDGER_TTL_DAYS = 30

# What each ledger actually reads back: publish_ledger names the earlier post and
# checks it is still live; engagement_ledger only asks "is this target in here".
_KEEP_FIELDS = {PUBLISHED_KEY: ("fp", "at", "url", "id"), ANSWERED_KEY: ("k", "at")}


def _size(value) -> int:
    return len(json.dumps(value))


def _stamp(entry: dict) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(entry.get("at") or ""))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _slim(entry: dict, fields: tuple[str, ...]) -> dict:
    slim = {k: entry[k] for k in fields if entry.get(k)}
    stamp = _stamp(entry)
    if stamp is not None:
        slim["at"] = stamp.isoformat(timespec="seconds")
    return slim


def _newest_that_fit(entries: list[dict], room: int) -> list[dict]:
    kept: list[dict] = []
    for entry in reversed(entries):
        room -= _size(entry) + 2                # ", " between entries
        if room < 0:
            break
        kept.append(entry)
    return kept[::-1]


def fit(meta: dict) -> dict:
    """``meta`` if it fits the budget, else a copy with its ledgers cut down to fit."""
    if _size(meta) <= META_BUDGET_CHARS:
        return meta
    ledgers = {key: [e for e in meta[key] if isinstance(e, dict)]
               for key in _KEEP_FIELDS if isinstance(meta.get(key), list)}
    room = META_BUDGET_CHARS - _size({**meta, **{key: [] for key in ledgers}})
    if not ledgers or room <= 0:
        # The ledgers are not what is too big. Emptying them would lose the guard
        # against repeats and still not fit, so let the store refuse it out loud.
        return meta

    before = {key: len(entries) for key, entries in ledgers.items()}
    cutoff = datetime.now(timezone.utc) - timedelta(days=LEDGER_TTL_DAYS)
    for key, entries in ledgers.items():
        ledgers[key] = [_slim(e, _KEEP_FIELDS[key]) for e in entries
                        if (_stamp(e) or cutoff) >= cutoff]

    # Smallest first, so what it does not need is left for the bigger one.
    waiting = len(ledgers)
    for key in sorted(ledgers, key=lambda k: _size(ledgers[k])):
        ledgers[key] = _newest_that_fit(ledgers[key], room // waiting)
        room -= sum(_size(e) + 2 for e in ledgers[key])
        waiting -= 1

    logger.info("Account data was over %d characters; ledger entries kept: %s",
                META_BUDGET_CHARS,
                ", ".join(f"{key} {len(ledgers[key])} of {before[key]}" for key in ledgers))
    return {**meta, **ledgers}

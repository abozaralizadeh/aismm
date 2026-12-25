"""An account's ``meta`` must always be saveable, with the newest ledger entries in it.

Live for a week on genaicomicbook: 120 recorded posts filled Azure's 32,000 characters
on their own, so every reply fingerprint failed to save and the next run could answer
the same comment again.
"""
import json
from datetime import datetime, timedelta, timezone

import pytest

from aismm import account_meta, cooldown, engagement_ledger, publish_ledger
from aismm.models import Account, PlatformName
from aismm.store.azure_store import MAX_PROPERTY_CHARS, AzureStore
from tests.test_azure_store import FakeTableClient

NOW = datetime.now(timezone.utc)


def _posts(n, *, days_ago=0):
    """Entries in the exact shape and size the live account holds."""
    return [{"fp": f"{i:064x}", "at": (NOW - timedelta(days=days_ago, minutes=n - i)).isoformat(),
             "url": f"https://www.instagram.com/p/{i:011d}/", "id": f"{i:017d}",
             "instruction": "a" * 32} for i in range(n)]


def _replies(n, *, days_ago=0):
    return [{"k": f"comment:{i:017d}",
             "at": (NOW - timedelta(days=days_ago, minutes=n - i)).isoformat(),
             "url": "", "instruction": "b" * 32} for i in range(n)]


@pytest.fixture()
def azure():
    return AzureStore(table_client=FakeTableClient())


def _account(store, meta):
    account = Account(platform=PlatformName.instagram, handle="genaicomicbook", external_id="1")
    account.meta_json = json.dumps(meta)            # as it already sits in the table
    return store.upsert_account(account, access_token="t")


def test_a_reply_is_recorded_on_an_account_whose_posts_fill_the_property(azure):
    account = _account(azure, {"page_id": "9", "published_fingerprints": _posts(120),
                               "answered_targets": _replies(12)})
    for i in range(40):
        engagement_ledger.record(account, azure, "comment", f"new-{i}")

    saved = azure.get_account(account.id)
    assert all(engagement_ledger.answered(saved, "comment", f"new-{i}") for i in range(40))
    assert engagement_ledger.answered(saved, "comment", f"{0:017d}")     # the old ones too
    assert publish_ledger.find(saved, f"{119:064x}")
    assert saved.meta["page_id"] == "9"


def test_recording_never_stops_however_long_it_goes_on(azure):
    account = _account(azure, {})
    for i in range(400):
        publish_ledger.record(account, azure, f"{i:064x}", url=f"https://i/p/{i}",
                              external_id=f"{i:017d}", instruction_id="a" * 32)
        engagement_ledger.record(account, azure, "dm", f"{i:0150d}")     # DM ids are long
        saved = azure.get_account(account.id)
        assert publish_ledger.find(saved, f"{i:064x}")
        assert engagement_ledger.answered(saved, "dm", f"{i:0150d}")
    assert len(saved.meta_json) <= account_meta.META_BUDGET_CHARS


def test_neither_ledger_can_push_the_other_out():
    fitted = account_meta.fit({"published_fingerprints": _posts(120),
                               "answered_targets": _replies(300)})
    assert len(fitted["published_fingerprints"]) >= 60
    assert len(fitted["answered_targets"]) >= 150
    assert fitted["published_fingerprints"][-1]["fp"] == f"{119:064x}"
    assert fitted["answered_targets"][-1]["k"] == f"comment:{299:017d}"


def test_what_blocks_nothing_any_more_goes_before_what_still_does():
    fitted = account_meta.fit({"published_fingerprints": _posts(60, days_ago=45) + _posts(60),
                               "answered_targets": _replies(60)})
    assert len(fitted["published_fingerprints"]) == 60
    assert len(fitted["answered_targets"]) == 60


def test_meta_that_fits_is_left_exactly_as_it_is():
    meta = {"published_fingerprints": _posts(5), "answered_targets": _replies(5, days_ago=90)}
    assert account_meta.fit(meta) is meta


def test_the_ledgers_are_not_emptied_when_something_else_is_too_big():
    meta = {"notes": "x" * 40_000, "published_fingerprints": _posts(3)}
    assert account_meta.fit(meta) is meta


def test_every_writer_goes_through_the_budget(azure):
    """A cooldown on a full account must save too, or it knocks on a blocked platform."""
    account = _account(azure, {"published_fingerprints": _posts(120),
                               "answered_targets": _replies(12)})
    cooldown.start(account, azure, 3600)
    assert cooldown.is_active(azure.get_account(account.id))


def test_the_budget_stays_under_the_store_limit():
    assert account_meta.META_BUDGET_CHARS < MAX_PROPERTY_CHARS

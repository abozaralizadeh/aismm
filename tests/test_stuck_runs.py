"""An instruction that keeps failing for the same reason stops retrying every slot.

Comicbook failed 36 runs in six days, one every four hours, each one saying in
new words that panel 6 of 2026-10-07 had no image. The reasons below are real,
copied from those runs: the guard has to see them as one failure even though no
two are worded alike.
"""
import datetime as dt
import logging

import pytest

from aismm import orchestrator, stuck
from aismm.dashboard import app as app_module
from aismm.models import Account, Instruction, PlatformName, PublishMode, RunStatus

REAL_REASONS = [
    "Episode 3 panel 6 image is unavailable, so the required panels 4 to 6 carousel "
    "cannot be completed with the page's original images.",
    "Episode 3 panels 4 to 6 cannot be posted as the required three-panel carousel "
    "because the source image for panel 6 is unavailable.",
    "Cannot create the required three-panel carousel because the original panel 6 "
    "image is unavailable.",
    "Could not post the required Episode 3 panels 4 to 6 carousel because the original "
    "Panel 6 image is missing.",
    "Cannot publish the required panels 4 to 6 carousel because panel 6's original "
    "image is unavailable.",
]
UNRELATED = [
    "The 2026-12-03 comic episode is not available yet, so I could not identify the arc.",
    "Instagram refused the publish: application request limit reached (code 4).",
    "Run exceeded 7200s and was abandoned.",
]


def _utc(hours=0):
    return dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=hours)


@pytest.fixture()
def pair(store):
    account = store.upsert_account(
        Account(platform=PlatformName.instagram, handle="genaicomicbook",
                external_id="1"), access_token="t")
    instruction = store.upsert_instruction(Instruction(
        name="Comicbook", schedule="every 4h", publish_mode=PublishMode.live,
        brief="Post the comic.", account_ids_json=f'["{account.id}"]'))
    return instruction, account, store


def _fail(pair, reason, hours=0):
    instruction, account, store = pair
    return stuck.record(store, instruction, store.get_account(account.id), "failed",
                        reason, now=_utc(hours))


# --- recognising "the same reason" ------------------------------------------------- #

@pytest.mark.parametrize("a", REAL_REASONS)
@pytest.mark.parametrize("b", REAL_REASONS)
def test_the_real_comicbook_reasons_read_as_one_failure(a, b):
    assert stuck.same_reason(a, b)


@pytest.mark.parametrize("other", UNRELATED)
def test_a_different_failure_is_not_the_same_reason(other):
    assert not stuck.same_reason(REAL_REASONS[0], other)


# --- the streak ---------------------------------------------------------------------- #

def test_three_in_a_row_marks_it_stuck(pair):
    instruction, account, store = pair
    for reason in REAL_REASONS[:2]:
        _fail(pair, reason)
    assert not stuck.is_stuck(store.get_account(account.id), instruction.id)
    _fail(pair, REAL_REASONS[2])
    assert stuck.is_stuck(store.get_account(account.id), instruction.id)


def test_the_alert_goes_out_once_per_streak(pair, caplog):
    with caplog.at_level(logging.ERROR, logger="aismm.stuck"):
        for reason in REAL_REASONS:                    # five failures
            _fail(pair, reason)
    alerts = [r for r in caplog.records if "NEEDS ATTENTION" in r.getMessage()]
    assert len(alerts) == 1
    assert "Comicbook" in alerts[0].getMessage()


def test_a_different_reason_starts_a_new_streak(pair):
    instruction, account, store = pair
    _fail(pair, REAL_REASONS[0])
    _fail(pair, REAL_REASONS[1])
    current = _fail(pair, UNRELATED[1])
    assert current["count"] == 1
    assert not stuck.is_stuck(store.get_account(account.id), instruction.id)


@pytest.mark.parametrize("status", ["published", "staged", "skipped"])
def test_a_run_that_did_not_fail_ends_the_streak(pair, status):
    instruction, account, store = pair
    for reason in REAL_REASONS[:3]:
        _fail(pair, reason)
    stuck.record(store, instruction, store.get_account(account.id), status)
    assert stuck.entry(store.get_account(account.id), instruction.id) == {}


def test_other_account_meta_survives(pair):
    """The streak shares account.meta with the ledger and the cooldown."""
    instruction, account, store = pair
    fresh = store.get_account(account.id)
    fresh.set_meta({**(fresh.meta or {}), "published_fingerprints": [{"fp": "x"}]})
    store.upsert_account(fresh)
    _fail(pair, REAL_REASONS[0])
    stuck.record(store, instruction, store.get_account(account.id), "published")
    assert store.get_account(account.id).meta["published_fingerprints"] == [{"fp": "x"}]


# --- skipping and resuming ------------------------------------------------------------ #

def _stuck_now(pair):
    for reason in REAL_REASONS[:3]:
        _fail(pair, reason)
    instruction, account, store = pair
    return instruction, store.get_account(account.id), store


def test_a_stuck_instruction_skips_the_next_slots(pair):
    instruction, account, _store = _stuck_now(pair)
    assert stuck.skip_reason(instruction, account, now=_utc(4))


def test_one_probe_a_day_still_runs(pair):
    instruction, account, _store = _stuck_now(pair)
    assert stuck.skip_reason(instruction, account, now=_utc(25)) == ""


def test_editing_the_brief_lets_the_next_slot_run(pair):
    instruction, account, _store = _stuck_now(pair)
    instruction.brief = "Post the comic. A missing panel is skipped."
    assert stuck.skip_reason(instruction, account, now=_utc(1)) == ""


def test_editing_the_note_lets_the_next_slot_run(pair):
    instruction, account, _store = _stuck_now(pair)
    assert stuck.skip_reason(instruction, account, note="skip panel 6", now=_utc(1)) == ""


# --- the orchestrator ------------------------------------------------------------------ #

@pytest.fixture()
def orch(pair, monkeypatch):
    instruction, account, store = pair
    monkeypatch.setattr(orchestrator, "get_store", lambda: store)
    calls = []

    async def fake_agent(acct, instr, st, run, prompt_override=""):
        calls.append(run.id)
        run.status = RunStatus.failed
        run.error = REAL_REASONS[len(calls) % len(REAL_REASONS)]
        st.update_run(run)
        return {"mode": "failed"}

    monkeypatch.setattr(orchestrator, "run_for_account", fake_agent)
    return instruction, account, store, calls


def test_scheduled_fires_stop_after_three_same_failures(orch):
    instruction, _account, _store, calls = orch
    results = [orchestrator.run_instruction(instruction.id)[0] for _ in range(5)]
    assert len(calls) == 3, "fires four and five must not run the agent"
    assert results[3]["status"] == "skipped" and results[3]["reason"] == "stuck"


def test_run_now_always_runs(orch):
    instruction, _account, _store, calls = orch
    for _ in range(3):
        orchestrator.run_instruction(instruction.id)
    orchestrator.run_instruction(instruction.id, manual=True)
    assert len(calls) == 4


def test_a_crash_counts_like_a_reported_failure(pair, monkeypatch):
    instruction, account, store = pair
    monkeypatch.setattr(orchestrator, "get_store", lambda: store)

    async def boom(*a, **kw):
        raise RuntimeError("the comic page timed out")

    monkeypatch.setattr(orchestrator, "run_for_account", boom)
    orchestrator.run_instruction(instruction.id)
    assert stuck.entry(store.get_account(account.id), instruction.id)["count"] == 1


# --- the dashboard --------------------------------------------------------------------- #

def test_the_dashboard_shows_it_and_the_real_next_try(pair, monkeypatch):
    instruction, account, store = _stuck_now(pair)
    monkeypatch.setattr(app_module.scheduler, "next_run_for", lambda _id: _utc(1))
    after = {}

    def next_after(_id, when):
        after["when"] = when
        return when + dt.timedelta(minutes=5)

    monkeypatch.setattr(app_module.scheduler, "next_run_after", next_after)
    info = app_module._next_run_info(instruction, store)
    assert info["stuck"] and info["stuck"][0]["count"] == 3
    assert info["skipped"] is True
    assert after["when"] == info["stuck_until"]


def test_resume_clears_it(pair, monkeypatch):
    instruction, account, store = _stuck_now(pair)
    monkeypatch.setattr(app_module, "get_store", lambda: store)
    monkeypatch.setattr(app_module, "_refresh_scheduler", lambda: None, raising=False)
    application = app_module.create_app()
    application.secret_key = "test"
    with application.test_client() as client:
        client.post(f"/instructions/{instruction.id}/resume")
    assert stuck.entry(store.get_account(account.id), instruction.id) == {}


# --- reasons in another language (Comicbook Farsi, 2027-01-02) --------------------------- #

PERSIAN = [
    "نمی‌توانم متن دقیق فارسی پنل‌های ۵ و ۶ را بخوانم، بنابراین کاروسل را منتشر نکردم.",
    "نمی‌توانم متن دقیق پنل‌های ۵ و ۶ را تأیید کنم، پس نمی‌توانم کاروسل را با اطمینان منتشر کنم.",
    "پنل‌های ۵ و ۶ را نتوانستم دقیق رونویسی کنم، بنابراین کاروسل پنل‌های ۴ تا ۶ منتشر نشد.",
]


def test_persian_reasons_count_as_the_same_failure(pair):
    assert stuck._words(PERSIAN[0]) >= {"پنل", "5", "6"}
    assert stuck.same_reason(PERSIAN[0], PERSIAN[1])
    assert not stuck.same_reason(PERSIAN[0], "اینستاگرام انتشار را رد کرد: سقف درخواست پر شده است.")
    for reason in PERSIAN:
        _fail(pair, reason)
    instruction, account, store = pair
    assert stuck.is_stuck(store.get_account(account.id), instruction.id)


def test_many_failures_in_a_row_are_stuck_whatever_they_say(pair, caplog):
    instruction, account, store = pair
    reasons = ["alpha broke", "متن خوانده نشد", "gamma timeout", "پنل پیدا نشد", "delta gone",
               "epsilon refused", "zeta lost"]
    for i, reason in enumerate(reasons, 1):
        _fail(pair, reason)
        assert stuck.is_stuck(store.get_account(account.id), instruction.id) is (i >= stuck.ANY_STREAK)
    assert caplog.text.count("NEEDS ATTENTION") == 1
    stuck.record(store, instruction, store.get_account(account.id), "published")
    assert not stuck.is_stuck(store.get_account(account.id), instruction.id)

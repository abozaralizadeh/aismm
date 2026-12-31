"""What a run cost: counted per call, priced, saved on the run and shown."""
import json
from types import SimpleNamespace as NS

import pytest

from aismm import costs
from aismm.config import model_prices
from aismm.models import Run


@pytest.fixture()
def meter():
    run = Run(instruction_id="i", account_id="a")
    meter, token = costs.start(run)
    yield meter
    costs.stop(token)


def _usage(sent, answered, cached=0, written=0):
    return NS(input_tokens=sent, output_tokens=answered,
              input_tokens_details=NS(cached_tokens=cached, cache_write_tokens=written))


def test_text_calls_are_priced_with_the_cache(meter):
    costs.add_text("gpt-6-luna", _usage(1_000_000, 100_000, cached=600_000, written=200_000))
    assert meter.total == pytest.approx(0.2 * .10 + 0.6 * .01 + 0.2 * .125 + 0.1 * .50)


def test_web_searches_are_counted_and_opened_pages_are_not(meter):
    costs.add_text("gpt-6-luna", _usage(0, 0), [
        NS(type="web_search_call", action=NS(type="search")),
        NS(type="web_search_call", action=NS(type="open_page")), NS(type="message")])
    assert meter.lines[("search", "web search")]["calls"] == 1
    assert meter.total == pytest.approx(costs.SEARCH_PRICE)


def test_video_and_images(meter):
    costs.add_video("Fal-MiniMax-H3-Max", 12, "768P")
    costs.add_video("Fal-MiniMax-H3-Max", 12, "768P")
    costs.add_image("gpt-image-2.5-sunburst", NS(
        output_tokens=6000, input_tokens_details=NS(text_tokens=1000, image_tokens=2000)))
    assert meter.total == pytest.approx(24 * .08 + (1000 * 5 + 2000 * 8 + 6000 * 30) / 1e6)


def test_an_unknown_model_is_said_not_guessed(meter):
    costs.add_text("my-deployment", _usage(1000, 1000))
    costs.add_video("H3", 10, "768P")
    shown = costs.describe(json.loads(meter.to_json()))
    assert shown["total"] == "$0.80 + unknown"
    assert shown["rows"][0]["usd"] == "price unknown"


def test_the_operator_can_set_a_price(meter, monkeypatch):
    prices = model_prices('{"text": {"my-deployment": {"input": 1, "output": 2}}}')
    monkeypatch.setattr(costs, "settings", NS(model_prices=prices))
    costs.add_text("my-deployment", _usage(1_000_000, 1_000_000))
    assert meter.total == 3
    assert model_prices("not json") == {} == model_prices("[1]")


def test_the_run_carries_the_cost_so_far(meter):
    """So a save in the middle of the run already has it."""
    costs.add_video("H3", 10, "768P")
    assert meter.run.cost["usd"] == pytest.approx(0.8)


def test_nothing_is_counted_outside_a_run():
    costs.add_video("H3", 10, "768P")
    costs.add_text("gpt-6-luna", _usage(1, 1))


def test_bookkeeping_never_raises(meter):
    costs.add_text("gpt-6-luna", NS())
    costs.add_image("gpt-image-2.5", None)


def test_a_run_without_a_cost_is_not_shown_as_free():
    assert costs.describe(Run(instruction_id="i", account_id="a").cost) is None
    assert costs.format_usd(0.004) == "under $0.01"


@pytest.mark.parametrize("fails", [False, True])
def test_the_cost_is_saved_even_when_the_run_fails(store, monkeypatch, fails):
    from aismm import orchestrator
    from aismm.models import Account, Instruction, PlatformName, RunStatus

    account = store.upsert_account(Account(platform=PlatformName.instagram, external_id="1"))
    instruction = store.upsert_instruction(Instruction(name="n", brief="b"))

    async def run_it(account, instruction, store, run, prompt):
        costs.add_video("H3", 10, "768P")
        run.status = RunStatus.published
        store.update_run(run)
        costs.add_text("gpt-6-luna", _usage(1_000_000, 0))      # after the last save
        if fails:
            raise RuntimeError("boom")
        return {"status": "published"}

    monkeypatch.setattr(orchestrator, "run_for_account", run_it)
    orchestrator._run_one(instruction, account, store)
    run = store.list_runs()[0]
    assert run.cost["usd"] == pytest.approx(0.9)
    assert run.status is (RunStatus.failed if fails else RunStatus.published)


def test_azure_keeps_the_cost_and_lists_it():
    from aismm.store import azure_store

    run = Run(instruction_id="i", account_id="a", cost_json='{"usd": 1}')
    entity = {**azure_store.AzureStore._run_to_entity(run), "RowKey": run.id}
    assert azure_store.AzureStore._run_from_entity(entity).cost == {"usd": 1}
    assert "cost_json" in azure_store._RUN_SUMMARY_FIELDS

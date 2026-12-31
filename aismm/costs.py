"""What a run spent on models: counted per call, priced from Azure's public price list.

The COUNTS are exact, because they come from the answers themselves (tokens, searches,
rendered seconds). The PRICE is the list price, in US dollars without tax, so the total is
an estimate of the bill: Azure reports real charges hours later, per resource and never per
run, and a deployment in a data zone or on a discount costs a little more or less.

One :class:`Meter` per run, kept in a context variable like the run's video pool, so the
LLM, image and video code can report without anybody passing it around. With no meter set
(a test, a script) reporting does nothing.

What a platform charges for its API (X bills every request) is NOT in here.
"""
from __future__ import annotations

import json
import logging
from contextvars import ContextVar

from .config import settings

logger = logging.getLogger("aismm.costs")

# Dollars per 1M tokens, global standard deployments, short context.
# https://prices.azure.com/api/retail/prices, read 2026-12-31. MODEL_PRICES overrides them.
TEXT_PRICES = {
    "gpt-6-luna": {"input": 0.10, "cached": 0.01, "cache_write": 0.125, "output": 0.50},
    "gpt-5.6-luna": {"input": 0.20, "cached": 0.02, "cache_write": 0.25, "output": 1.20},
}
IMAGE_PRICES = {
    "gpt-image-2": {"text": 5.0, "text_cached": 1.25, "image": 8.0, "image_cached": 2.0,
                    "output": 30.0},          # also 2.5 and 2.6: same prices
    "gpt-image-1.5": {"text": 5.0, "text_cached": 1.25, "image": 8.0, "image_cached": 2.0,
                      "output": 32.0},
}
VIDEO_PRICES = {"480P": 0.05, "768P": 0.08, "1080P": 0.16}      # dollars per second
SEARCH_PRICE = 0.014                                            # dollars per web search

_LABELS = {"text": "Text model", "image": "Images", "video": "Video", "search": "Web search"}

_METER: ContextVar["Meter | None"] = ContextVar("aismm_cost_meter", default=None)


def _price(kind: str, table: dict, model: str):
    """The price of ``model``: the operator's own entry first, then the longest name match."""
    name = (model or "").lower()
    for prices in (settings.model_prices.get(kind) or {}, table):
        for known in sorted(prices, key=len, reverse=True):
            if known.lower() in name:
                return prices[known]
    return None


def _count(value) -> int:
    return int(value or 0)


class Meter:
    """Adds up one run. Lines are kept per (kind, model), each with its raw counts."""

    def __init__(self, run=None):
        self.run = run
        self.lines: dict[tuple[str, str], dict] = {}

    def add(self, kind: str, model: str, usd: float | None, **counts) -> None:
        line = self.lines.setdefault((kind, model), {"kind": kind, "model": model,
                                                     "calls": 0, "usd": 0.0})
        line["calls"] += 1
        for name, value in counts.items():
            line[name] = line.get(name, 0) + value
        if usd is None:
            line["unpriced"] = True
        else:
            line["usd"] = round(line["usd"] + usd, 6)
        if self.run is not None:
            # On the row in memory, so every save the run makes on its way carries it.
            self.run.cost_json = self.to_json()

    @property
    def total(self) -> float:
        return round(sum(line["usd"] for line in self.lines.values()), 6)

    def to_json(self) -> str:
        return json.dumps({"usd": self.total, "lines": list(self.lines.values())})


def start(run=None):
    """Meter everything from here on in this context. Give the result to :func:`stop`."""
    meter = Meter(run)
    return meter, _METER.set(meter)


def stop(token) -> None:
    _METER.reset(token)


def _record(kind: str, model: str, usd: float | None, **counts) -> None:
    meter = _METER.get()
    if meter is None:
        return
    meter.add(kind, model, usd, **counts)


def add_text(model: str, usage, output=()) -> None:
    """One model call. ``output`` is its answer, where the hosted web searches show up."""
    if _METER.get() is None or usage is None:
        return
    try:
        details = getattr(usage, "input_tokens_details", None)
        cached = _count(getattr(details, "cached_tokens", 0))
        written = _count(getattr(details, "cache_write_tokens", 0))
        sent, answered = _count(usage.input_tokens), _count(usage.output_tokens)
        price = _price("text", TEXT_PRICES, model)
        usd = None
        if price:
            fresh = max(sent - cached - written, 0)
            usd = (fresh * price["input"] + cached * price.get("cached", price["input"])
                   + written * price.get("cache_write", price["input"])
                   + answered * price["output"]) / 1e6
        _record("text", model, usd, input=sent, cached=cached, output=answered)
        for item in output or ():
            if getattr(item, "type", "") != "web_search_call":
                continue
            action = getattr(getattr(item, "action", None), "type", "search")
            if action == "search":             # opening a found page is not billed
                _record("search", "web search",
                        float(settings.model_prices.get("search", SEARCH_PRICE)))
    except Exception as exc:  # noqa: BLE001 - bookkeeping must never fail a run
        logger.warning("Could not count a model call: %s", exc)


def add_image(model: str, usage) -> None:
    if _METER.get() is None:
        return
    try:
        price, usd = _price("image", IMAGE_PRICES, model), None
        details = getattr(usage, "input_tokens_details", None)
        text = _count(getattr(details, "text_tokens", 0))
        pictures = _count(getattr(details, "image_tokens", 0))
        drawn = _count(getattr(usage, "output_tokens", 0))
        if price and usage is not None:
            usd = (text * price["text"] + pictures * price["image"]
                   + drawn * price["output"]) / 1e6
        _record("image", model, usd, output=drawn, input=text + pictures)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not count an image: %s", exc)


def add_video(model: str, seconds: float, resolution: str) -> None:
    """One delivered clip. Billed by the length asked for; a refused clip is not counted."""
    if _METER.get() is None:
        return
    prices = {**VIDEO_PRICES, **(settings.model_prices.get("video") or {})}
    rate = prices.get((resolution or "").upper())
    _record("video", f"{model} {resolution}", None if rate is None else seconds * rate,
            seconds=seconds)


# --- showing it --------------------------------------------------------------------- #

def format_usd(value: float) -> str:
    if value <= 0:
        return "$0"
    return "under $0.01" if value < 0.01 else f"${value:,.2f}"


def describe(cost: dict) -> dict | None:
    """``Run.cost`` for the page: a total and one plain line per kind. None = not recorded."""
    lines = (cost or {}).get("lines")
    if not lines:
        return None
    rows = []
    for line in lines:
        kind, calls = line.get("kind", ""), line.get("calls", 0)
        if kind == "text":
            what = f"{calls} calls, {line.get('input', 0) + line.get('output', 0):,} tokens"
        elif kind == "video":
            what = f"{calls} clip{'s' if calls != 1 else ''}, {line.get('seconds', 0):g} seconds"
        elif kind == "image":
            what = f"{calls} image{'s' if calls != 1 else ''}"
        else:
            what = f"{calls} search{'es' if calls != 1 else ''}"
        rows.append({"label": _LABELS.get(kind, kind), "model": line.get("model", ""),
                     "what": what,
                     "usd": "price unknown" if line.get("unpriced")
                     else format_usd(line.get("usd", 0.0))})
    unknown = any(line.get("unpriced") for line in lines)
    total = format_usd(float(cost.get("usd") or 0.0))
    return {"total": f"{total} + unknown" if unknown else total, "rows": rows,
            "unknown": unknown}

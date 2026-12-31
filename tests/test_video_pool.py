"""video pool: index alignment, job-level round-robin, and failover.

No network: the client's ``create_clip`` is monkeypatched, so these exercise the
load-balancing logic only.
"""
import asyncio
import time
import types

import httpx
import pytest

from aismm.config import VideoSettings
from aismm.tools import video_client, video_config
from aismm.tools.video_client import ClipRefused, ClipRequest

REQUEST = ClipRequest("p", 8)


def _with_max_attempts(monkeypatch, value, *, health_ttl_seconds=900):
    """Settings is a frozen singleton, so swap the name the module reads.

    The inner object is a REAL ``VideoSettings``, not a namespace with the one
    field in use: a hand-rolled stand-in silently loses every field added later,
    and `health_ttl_seconds` broke nine tests that way.
    """
    monkeypatch.setattr(video_config, "settings",
                        types.SimpleNamespace(video=VideoSettings(
                            max_attempts=value, health_ttl_seconds=health_ttl_seconds)))


@pytest.fixture()
def pool3(monkeypatch):
    """A three-resource pool with the round-robin cursor reset.

    Also pins ``max_attempts`` to auto so the tests don't depend on a developer's
    real ``.env`` (settings are read at import time).
    """
    resources = [
        {"endpoint": f"https://r{i}.services.ai.azure.com", "key": f"key{i}", "model": "Fal-MiniMax-H3-Max"}
        for i in range(3)
    ]
    monkeypatch.setattr(video_config, "pool", lambda: list(resources))
    monkeypatch.setattr(video_config, "_rr_index", 0, raising=False)
    _with_max_attempts(monkeypatch, 0)
    return resources


# --- config: endpoints/keys/models align by index ---------------------------- #

def test_pool_aligns_keys_and_models_by_index():
    s = VideoSettings(endpoints=["https://a", "https://b"], keys=["ka", "kb"],
                     models=["Fal-MiniMax-H3-Max", "other-deployment"])
    assert s.pool() == [
        {"endpoint": "https://a", "key": "ka", "model": "Fal-MiniMax-H3-Max"},
        {"endpoint": "https://b", "key": "kb", "model": "other-deployment"},
    ]


def test_single_key_and_model_apply_to_every_endpoint():
    s = VideoSettings(endpoints=["https://a", "https://b"], keys=["shared"], models=["Fal-MiniMax-H3-Max"])
    assert [r["key"] for r in s.pool()] == ["shared", "shared"]
    assert [r["model"] for r in s.pool()] == ["Fal-MiniMax-H3-Max", "Fal-MiniMax-H3-Max"]


def test_pool_disabled_without_a_key():
    assert VideoSettings(endpoints=["https://a"], keys=[]).enabled is False


# --- round-robin -------------------------------------------------------------- #

def test_next_resource_cycles_through_the_pool(pool3):
    endpoints = [r["endpoint"] for r in pool3]
    picked = [video_config.next_resource()["endpoint"] for _ in range(7)]
    assert picked == (endpoints * 3)[:7]


def test_next_resource_skips_excluded_endpoints(pool3):
    excluded = {pool3[0]["endpoint"], pool3[1]["endpoint"]}
    for _ in range(5):
        assert video_config.next_resource(exclude_endpoints=excluded)["endpoint"] \
            == pool3[2]["endpoint"]


def test_exclusion_is_ignored_when_it_would_empty_the_pool(pool3):
    all_endpoints = {r["endpoint"] for r in pool3}
    assert video_config.next_resource(exclude_endpoints=all_endpoints)["endpoint"] in all_endpoints


def test_next_resource_raises_when_unconfigured(monkeypatch):
    monkeypatch.setattr(video_config, "pool", list)
    with pytest.raises(RuntimeError, match="No video resources configured"):
        video_config.next_resource()


def test_max_attempts_auto_walks_the_pool_capped_at_three(monkeypatch, pool3):
    _with_max_attempts(monkeypatch, 0)
    assert video_config.max_attempts() == 3          # 3-resource pool
    monkeypatch.setattr(video_config, "pool", lambda: pool3[:2])
    assert video_config.max_attempts() == 2          # never more than the pool
    monkeypatch.setattr(video_config, "pool", list)
    assert video_config.max_attempts() == 1          # empty pool still attempts once


def test_max_attempts_env_override_is_clamped_to_the_pool(monkeypatch, pool3):
    _with_max_attempts(monkeypatch, 5)
    assert video_config.max_attempts() == 3
    _with_max_attempts(monkeypatch, 1)
    assert video_config.max_attempts() == 1


# --- failover ----------------------------------------------------------------- #

def test_failover_moves_to_a_different_resource(pool3, monkeypatch):
    """A failing resource must not consume every attempt (the 401-out-of-credits case)."""
    seen = []

    async def fake_create_clip(resource, request):
        seen.append(resource["endpoint"])
        if len(seen) < 3:
            raise httpx.ConnectError("boom")
        return b"MP4"

    monkeypatch.setattr(video_client, "create_clip", fake_create_clip)
    mp4, resource = asyncio.run(
        video_client.create_clip_with_failover(REQUEST))

    assert mp4 == b"MP4"
    assert resource["endpoint"] == seen[-1]      # the resource that actually served it
    assert len(set(seen)) == 3                   # each attempt on a DIFFERENT resource


def test_failover_gives_up_with_the_azure_error_body(pool3, monkeypatch):
    request = httpx.Request("POST", "https://r0.services.ai.azure.com/providers/falai/v1/minimax/h3-max/text-to-video")
    response = httpx.Response(401, request=request, text='{"error":"out of credits"}')

    async def always_401(resource, request):
        raise httpx.HTTPStatusError("401", request=request, response=response)

    monkeypatch.setattr(video_client, "create_clip", always_401)
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(video_client.create_clip_with_failover(REQUEST))

    # The Azure body is what says *why* — httpx's own message stops at the status.
    assert "out of credits" in str(exc.value)
    assert "3 resource(s)" in str(exc.value)


def test_every_resource_is_named_in_the_failure_not_just_the_last(pool3, monkeypatch):
    """Three days of failed video runs were reported as ONE 404.

    The old message kept the last exception, so a pool whose members fail for
    DIFFERENT reasons (a rotated key on one, no video deployment on the other)
    read as a single problem on a single resource — and the resource named was
    whichever answered last.
    """
    request = httpx.Request("POST", "https://r0.services.ai.azure.com/providers/falai/v1/minimax/h3-max/text-to-video")
    bodies = {
        "https://r0.services.ai.azure.com": (401, "invalid subscription key"),
        "https://r1.services.ai.azure.com": (404, "The API deployment for this resource does not exist"),
        "https://r2.services.ai.azure.com": (429, "too many requests"),
    }

    async def per_resource(resource, _clip):
        status, text = bodies[resource["endpoint"]]
        raise httpx.HTTPStatusError(
            str(status), request=request,
            response=httpx.Response(status, request=request, text=text))

    monkeypatch.setattr(video_client, "create_clip", per_resource)
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(video_client.create_clip_with_failover(REQUEST))

    message = str(exc.value)
    for host in ("r0.services.ai.azure.com", "r1.services.ai.azure.com", "r2.services.ai.azure.com"):
        assert host in message
    assert "api-key is rejected" in message          # the 401, explained
    assert "no 'Fal-MiniMax-H3-Max' deployment" in message       # the 404, explained
    assert "too many requests" in message            # the 429, verbatim
    # One resource may recover, so this must NOT claim the whole pool is broken.
    assert "may be temporary" in message


def test_a_pool_that_is_entirely_misconfigured_says_so(pool3, monkeypatch):
    """Retrying is hopeless here, and the operator has to be told that."""
    request = httpx.Request("POST", "https://r0.services.ai.azure.com/providers/falai/v1/minimax/h3-max/text-to-video")
    response = httpx.Response(401, request=request, text="invalid subscription key")

    async def always_401(resource, request):
        raise httpx.HTTPStatusError("401", request=request, response=response)

    monkeypatch.setattr(video_client, "create_clip", always_401)
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(video_client.create_clip_with_failover(REQUEST))

    assert "Every resource in the pool is misconfigured" in str(exc.value)
    assert "smoke_video.py --check" in str(exc.value)


def test_a_resource_already_known_unusable_is_not_asked_again(pool3, monkeypatch):
    """One shot proves a resource dead; the rest of the sequence must not re-pay for it."""
    request = httpx.Request("POST", "https://r0.services.ai.azure.com/providers/falai/v1/minimax/h3-max/text-to-video")
    response = httpx.Response(401, request=request, text="invalid subscription key")
    seen = []

    async def dead_r0(resource, request):
        seen.append(resource["endpoint"])
        if resource["endpoint"] == "https://r0.services.ai.azure.com":
            raise httpx.HTTPStatusError("401", request=request, response=response)
        return b"MP4"

    monkeypatch.setattr(video_client, "create_clip", dead_r0)
    known: dict[str, str] = {}
    for _ in range(3):
        asyncio.run(video_client.create_clip_with_failover(REQUEST, unusable=known))

    assert list(known) == ["https://r0.services.ai.azure.com"]
    assert seen.count("https://r0.services.ai.azure.com") == 1


def test_a_skipped_resource_is_still_named_when_everything_fails(pool3, monkeypatch):
    """Skipping must never hide a resource: it is the whole diagnosis."""
    request = httpx.Request("POST", "https://r0.services.ai.azure.com/providers/falai/v1/minimax/h3-max/text-to-video")
    response = httpx.Response(404, request=request,
                              text="The API deployment for this resource does not exist")

    async def always_404(resource, request):
        raise httpx.HTTPStatusError("404", request=request, response=response)

    monkeypatch.setattr(video_client, "create_clip", always_404)
    known = {"https://r0.services.ai.azure.com": "its api-key is rejected (measured earlier)"}
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(video_client.create_clip_with_failover(REQUEST, unusable=known))

    assert "r0.services.ai.azure.com" in str(exc.value)      # never asked, still reported
    assert "api-key is rejected" in str(exc.value)


@pytest.mark.parametrize("status, body, expected", [
    (401, "invalid subscription key", "api-key is rejected"),
    (403, "forbidden", "api-key is rejected"),
    (404, "The API deployment for this resource does not exist", "no 'Fal-MiniMax-H3-Max' deployment"),
    (404, "not found", "does not serve the MiniMax H3 Max video API"),
    (400, '{"error_type":"wrong_deployment_name"}', "no 'Fal-MiniMax-H3-Max' deployment"),
    (400, '{"error_type":"unknown_model"}', "does not serve"),
    (429, "rate limited", ""),          # busy, not broken — retrying elsewhere may work
    (500, "server error", ""),
    (None, "", ""),                     # a timeout: nothing was answered at all
])
def test_permanent_failures_are_told_apart_from_passing_ones(status, body, expected):
    reason = video_client._permanent_reason(status, body, {"model": "Fal-MiniMax-H3-Max"})
    assert (expected in reason) if expected else (reason == "")


# --- the free health check ----------------------------------------------------- #

def _checking(monkeypatch, status, payload):
    """Answer the deployments listing with ``payload`` (text or JSON)."""
    def handler(request):
        assert "api-version=2022-12-01" in str(request.url), "the newer surfaces 404 here"
        if isinstance(payload, str):
            return httpx.Response(status, request=request, text=payload)
        return httpx.Response(status, request=request, json=payload)

    transport = httpx.MockTransport(handler)
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kw: original(**{**kw, "transport": transport}))


def test_a_resource_with_the_model_deployed_is_healthy(monkeypatch):
    _checking(monkeypatch, 200, {"data": [{"id": "gpt-4.1"}, {"id": "Fal-MiniMax-H3-Max"}]})
    result = asyncio.run(video_client.check_resource(
        {"endpoint": "https://r0.services.ai.azure.com", "key": "k", "model": "Fal-MiniMax-H3-Max"}))
    assert result["ok"] is True


def test_a_resource_without_the_model_names_what_it_does_have(monkeypatch):
    """The pool carried a member that had never had the model on it; only a create ever said so."""
    _checking(monkeypatch, 200, {"data": [{"id": "gpt-4.1"}, {"id": "model-router"}]})
    result = asyncio.run(video_client.check_resource(
        {"endpoint": "https://r1.services.ai.azure.com", "key": "k", "model": "Fal-MiniMax-H3-Max"}))
    assert result["ok"] is False
    assert "no 'Fal-MiniMax-H3-Max' deployment" in result["detail"]
    assert "gpt-4.1" in result["detail"] and "model-router" in result["detail"]


def test_a_failed_deployment_is_not_healthy(monkeypatch):
    """What a retired model looks like: still listed, status "failed", every create a 400."""
    _checking(monkeypatch, 200, {"data": [{"id": "Fal-MiniMax-H3-Max", "status": "failed"},
                                          {"id": "gpt-image-2", "status": "succeeded"}]})
    result = asyncio.run(video_client.check_resource(
        {"endpoint": "https://r0.services.ai.azure.com", "key": "k", "model": "Fal-MiniMax-H3-Max"}))
    assert result["ok"] is False
    assert "'failed'" in result["detail"] and "retire" in result["detail"]


def test_a_rotated_key_is_reported_as_the_key(monkeypatch):
    _checking(monkeypatch, 401, "invalid subscription key")
    result = asyncio.run(video_client.check_resource(
        {"endpoint": "https://r0.services.ai.azure.com", "key": "stale", "model": "Fal-MiniMax-H3-Max"}))
    assert result["ok"] is False and "api-key is rejected" in result["detail"]


def test_a_check_never_raises(monkeypatch):
    """It is a diagnostic; an unreachable host is an answer, not a crash."""
    def boom(request):
        raise httpx.ConnectError("no route to host", request=request)

    _transport = httpx.MockTransport(boom)
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kw: original(**{**kw, "transport": _transport}))
    result = asyncio.run(video_client.check_resource(
        {"endpoint": "https://gone.services.ai.azure.com", "key": "k", "model": "Fal-MiniMax-H3-Max"}))
    assert result["ok"] is False and "unreachable" in result["detail"]


def test_format_http_error_includes_status_url_and_body():
    request = httpx.Request("POST", "https://r0.services.ai.azure.com/providers/falai/v1/minimax/h3-max/text-to-video")
    response = httpx.Response(429, request=request, text="rate limited")
    msg = video_client.format_http_error(
        httpx.HTTPStatusError("429", request=request, response=response))
    assert "429" in msg and "h3-max" in msg and "rate limited" in msg


# --- the pool REMEMBERS which resources are dead ------------------------------- #
# The whole point of a pool is to route around a resource that is down — an
# expired subscription, a rotated key, a model never deployed. That only works if
# the knowledge outlives the clip that bought it. It used to die with the caller
# (a per-sequence `unusable` dict), so every run started blind, the round-robin
# handed out the same dead resource first, and every run paid the same 401 before
# reaching the one that works. Observed on run 5afab777: veronica 401, then gioak
# — on a pool where veronica had been dead for days.

def test_a_dead_resource_is_skipped_by_later_picks(pool3):
    video_config.mark_unusable(pool3[0], "its api-key is rejected")
    picked = {video_config.next_resource()["endpoint"] for _ in range(6)}
    assert pool3[0]["endpoint"] not in picked
    assert picked == {pool3[1]["endpoint"], pool3[2]["endpoint"]}


def test_load_is_still_spread_across_the_ones_that_work(pool3):
    """Skipping the dead member must not collapse onto a single survivor."""
    video_config.mark_unusable(pool3[0], "no deployment")
    picked = [video_config.next_resource()["endpoint"] for _ in range(6)]
    assert picked.count(pool3[1]["endpoint"]) == 3
    assert picked.count(pool3[2]["endpoint"]) == 3


def test_the_verdict_expires_so_a_fixed_pool_heals_itself(monkeypatch, pool3):
    """A rotated key and a missing deployment are both fixed in Azure, where this
    process cannot see it — so a permanent-forever blacklist would need a restart
    to undo."""
    _with_max_attempts(monkeypatch, 0, health_ttl_seconds=60)
    video_config.mark_unusable(pool3[0], "its api-key is rejected")
    assert video_config.unusable_reason(pool3[0])

    # Capture the real clock FIRST — patching `time.time` and then calling it
    # inside the replacement is unbounded recursion.
    later = time.time() + 61
    monkeypatch.setattr(video_config.time, "time", lambda: later)
    assert video_config.unusable_reason(pool3[0]) == ""
    assert pool3[0]["endpoint"] in {video_config.next_resource()["endpoint"] for _ in range(6)}


def test_a_new_key_for_the_same_endpoint_starts_clean(pool3):
    """The fix for a rejected key is a DIFFERENT key on that same endpoint. Keying
    the verdict on the endpoint alone would leave the fixed resource skipped."""
    video_config.mark_unusable(pool3[0], "its api-key is rejected")
    rotated = {**pool3[0], "key": "rotated-key"}
    assert video_config.unusable_reason(rotated) == ""


def test_success_clears_an_earlier_verdict(pool3):
    video_config.mark_unusable(pool3[0], "its api-key is rejected")
    video_config.mark_healthy(pool3[0])
    assert video_config.unusable_reason(pool3[0]) == ""


def test_a_pool_where_everything_is_marked_bad_still_tries(pool3):
    """Stepping aside must never become "nothing to try" — a stale verdict has to
    be able to be wrong."""
    for r in pool3:
        video_config.mark_unusable(r, "no deployment")
    assert video_config.next_resource()["endpoint"] in {r["endpoint"] for r in pool3}


def test_the_memory_can_be_switched_off(monkeypatch, pool3):
    _with_max_attempts(monkeypatch, 0, health_ttl_seconds=0)
    video_config.mark_unusable(pool3[0], "its api-key is rejected")
    assert video_config.unusable_reason(pool3[0]) == ""


def test_known_unusable_reports_what_is_being_skipped(pool3):
    video_config.mark_unusable(pool3[1], "no 'Fal-MiniMax-H3-Max' deployment")
    assert video_config.known_unusable() == {pool3[1]["endpoint"]: "no 'Fal-MiniMax-H3-Max' deployment"}


# --- and the failover both FEEDS and READS that memory -------------------------- #

def _failing(monkeypatch, status_by_endpoint, *, ok_endpoint=None):
    """create_clip that fails per endpoint, and records who was asked."""
    asked = []

    async def fake_create(resource, request):
        asked.append(resource["endpoint"])
        if resource["endpoint"] == ok_endpoint:
            return b"mp4"
        status = status_by_endpoint.get(resource["endpoint"], 500)
        request = httpx.Request("POST", f"{resource['endpoint']}/providers/falai/v1/minimax/h3-max/text-to-video")
        response = httpx.Response(status, request=request,
                                  text='{"error":{"message":"denied"}}')
        raise httpx.HTTPStatusError("boom", request=request, response=response)

    monkeypatch.setattr(video_client, "create_clip", fake_create)
    return asked


def test_a_dead_resource_is_not_asked_again_on_the_NEXT_call(monkeypatch, pool3):
    """The across-runs claim: one clip pays for the discovery, later ones don't."""
    dead, alive = pool3[0]["endpoint"], pool3[1]["endpoint"]
    asked = _failing(monkeypatch, {dead: 401}, ok_endpoint=alive)

    asyncio.run(video_client.create_clip_with_failover(REQUEST))
    first_round = list(asked)
    asked.clear()

    # A separate call with its OWN empty `unusable` dict — i.e. the next run.
    asyncio.run(video_client.create_clip_with_failover(REQUEST))
    assert dead in first_round, "the first call should have discovered it"
    assert dead not in asked, "the second call paid for the same discovery again"


def test_a_transient_failure_is_not_remembered(monkeypatch, pool3):
    """429/5xx say nothing about whether the resource can serve the model."""
    flaky, alive = pool3[0]["endpoint"], pool3[1]["endpoint"]
    _failing(monkeypatch, {flaky: 503}, ok_endpoint=alive)
    asyncio.run(video_client.create_clip_with_failover(REQUEST))
    assert video_config.unusable_reason(pool3[0]) == ""


def test_a_pool_of_stale_verdicts_recovers_on_the_first_success(monkeypatch, pool3):
    """Every member marked dead, but the pool has since been fixed. The fallback
    tries one anyway, it works, and that verdict is cleared — so the pool climbs
    back out without a restart."""
    async def always_ok(resource, request):
        return b"mp4"

    monkeypatch.setattr(video_client, "create_clip", always_ok)
    for r in pool3:
        video_config.mark_unusable(r, "stale verdict")

    _mp4, served = asyncio.run(
        video_client.create_clip_with_failover(REQUEST))
    assert video_config.unusable_reason(served) == ""
    assert served["endpoint"] not in video_config.known_unusable()


def test_the_skip_is_logged_when_it_changes_not_once_per_clip(monkeypatch, pool3, caplog):
    """An eight-shot sequence repeating the same paragraph eight times is the
    noise that hides the line that matters."""
    dead, alive = pool3[0]["endpoint"], pool3[1]["endpoint"]
    _failing(monkeypatch, {dead: 401}, ok_endpoint=alive)

    asyncio.run(video_client.create_clip_with_failover(REQUEST))   # discovers
    with caplog.at_level("INFO", logger="aismm.video"):
        for _ in range(5):
            asyncio.run(video_client.create_clip_with_failover(REQUEST))
    said = [r for r in caplog.records if "routing around" in r.getMessage()]
    assert len(said) == 1, f"logged {len(said)} times for five clips"
    assert dead.split("://")[-1] in said[0].getMessage()


def test_recovery_is_logged_too(monkeypatch, pool3, caplog):
    video_config.mark_unusable(pool3[0], "its api-key is rejected")
    video_client._reported_skips.update({pool3[0]["endpoint"]})
    _failing(monkeypatch, {}, ok_endpoint=pool3[1]["endpoint"])
    video_config.reset_health()
    with caplog.at_level("INFO", logger="aismm.video"):
        asyncio.run(video_client.create_clip_with_failover(REQUEST))
    assert any("healthy again" in r.getMessage() for r in caplog.records)


# --- rate limits: a full resource is skipped, not failed ------------------------- #

def test_a_throttled_resource_is_set_aside_and_another_takes_the_clip(monkeypatch, pool3):
    """The deployments allow 2 requests a minute; a 429 is a queue, not a fault."""
    asked = []

    async def create(resource, request):
        asked.append(resource["endpoint"])
        if resource["endpoint"] == pool3[0]["endpoint"]:
            raise video_client._Throttled(30)
        return b"mp4"

    monkeypatch.setattr(video_client, "create_clip", create)
    for _ in range(4):
        asyncio.run(video_client.create_clip_with_failover(REQUEST, max_attempts=1))
    assert asked.count(pool3[0]["endpoint"]) == 1, "it said when to come back"
    assert video_config.unusable_reason(pool3[0]) == "", "busy is not broken"


def test_when_every_resource_is_full_the_clip_waits(monkeypatch, pool3):
    waits, asked = [], []

    async def sleep(seconds):
        waits.append(seconds)
        video_config._busy_until.clear()

    async def create(resource, request):
        asked.append(resource["endpoint"])
        if len(asked) <= 3:
            raise video_client._Throttled(12)
        return b"mp4"

    monkeypatch.setattr(video_client, "create_clip", create)
    monkeypatch.setattr(video_client.asyncio, "sleep", sleep)
    mp4, _ = asyncio.run(video_client.create_clip_with_failover(REQUEST))
    assert mp4 == b"mp4" and len(waits) == 1 and 0 < waits[0] <= 12


# --- a refusal is an answer, not a broken resource ------------------------------- #

def test_a_refused_request_is_not_tried_on_the_whole_pool(monkeypatch, pool3):
    asked = []

    async def refuse(resource, request):
        asked.append(resource["endpoint"])
        raise ClipRefused("content_policy_violation", "flagged", "prompt")

    monkeypatch.setattr(video_client, "create_clip", refuse)
    with pytest.raises(ClipRefused):
        asyncio.run(video_client.create_clip_with_failover(REQUEST))
    assert len(asked) == 1 and video_config.known_unusable() == {}


@pytest.mark.parametrize("where, about_input", [
    ("input.image_url", True), ("reference_image_urls.0", True),
    ("reference_audio_urls", True), ("prompt", False), ("", False)])
def test_a_refusal_knows_whether_a_picture_is_to_blame(where, about_input):
    assert ClipRefused("x", "y", where).about_input is about_input


# --- the wire: what Foundry was measured to want ---------------------------------- #

R0 = {"endpoint": "https://r0.services.ai.azure.com", "key": "k0", "model": "my-h3"}
BASE = "/providers/falai/v1/minimax/h3-max"


def _wire(monkeypatch, *, result, video_host="r0.services.ai.azure.com"):
    """A fake Foundry: accepts, reports COMPLETED, then answers ``result``."""
    seen = []

    def handler(request):
        seen.append(request)
        path = request.url.path
        if request.method == "POST":
            return httpx.Response(200, json={"request_id": "abc", "status": "IN_QUEUE"})
        if path == f"{BASE}/requests/abc/status":
            return httpx.Response(200, json={"status": "COMPLETED"})
        if path == f"{BASE}/requests/abc":
            status, body = result
            return httpx.Response(status, json=body)
        return httpx.Response(200, content=b"MP4")

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kw: original(**{**kw, "transport": httpx.MockTransport(handler)}))
    monkeypatch.setattr(video_client, "_POLL_SECONDS", 0)
    return seen


def _ok(host="r0.services.ai.azure.com"):
    return 200, {"video": {"url": f"https://{host}/providers/falai/v1/assets/abc/v"}}


def test_a_clip_is_submitted_polled_and_downloaded_with_the_key(monkeypatch):
    import json

    seen = _wire(monkeypatch, result=_ok())
    assert asyncio.run(video_client.create_clip(R0, ClipRequest("hello", 9))) == b"MP4"
    body = json.loads(seen[0].content)
    assert seen[0].url.path == f"{BASE}/text-to-video"
    assert body["model"] == "my-h3" and body["duration"] == 9 and body["aspect_ratio"] == "9:16"
    # Required on Foundry, and "disabled" so nobody rewrites the agent's lines and timings.
    assert body["prompt_expansion_mode"] == "disabled"
    assert all(r.headers["api-key"] == "k0" for r in seen), "the download is a 401 without it"


def test_the_key_never_goes_to_another_host(monkeypatch):
    seen = _wire(monkeypatch, result=_ok("cdn.example.com"))
    asyncio.run(video_client.create_clip(R0, REQUEST))
    assert seen[-1].url.host == "cdn.example.com" and "api-key" not in seen[-1].headers


@pytest.mark.parametrize("request_, route, has_aspect", [
    (ClipRequest("p", 5), "text-to-video", True),
    (ClipRequest("p", 5, first_frame=b"j"), "image-to-video", False),
    (ClipRequest("p", 5, first_frame=b"j", images=(b"i",)), "reference-to-video", True),
    (ClipRequest("p", 5, voices=(b"v",)), "reference-to-video", True),
])
def test_the_route_follows_what_is_attached(request_, route, has_aspect):
    assert request_.route == route
    assert ("aspect_ratio" in request_.body("m")) is has_aspect


def test_a_completed_job_can_still_be_a_refusal(monkeypatch):
    """The status says COMPLETED; the reason is the 422 body of the result call."""
    _wire(monkeypatch, result=(422, {"detail": [{
        "loc": ["body", "input.image_url"], "msg": "Failed to load the image.",
        "type": "image_load_error"}]}))
    with pytest.raises(ClipRefused) as exc:
        asyncio.run(video_client.create_clip(R0, REQUEST))
    assert exc.value.code == "image_load_error" and exc.value.about_input


def test_the_providers_own_trouble_is_worth_another_resource(monkeypatch):
    _wire(monkeypatch, result=(422, {"detail": [{
        "loc": ["body"], "msg": "oops", "type": "generation_timeout"}]}))
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(video_client.create_clip(R0, REQUEST))
    assert not isinstance(exc.value, ClipRefused)


def test_a_bad_parameter_arrives_as_a_json_string_and_is_still_read():
    response = httpx.Response(400, json={
        "detail": '[{"type":"less_than_equal","loc":["duration"],"msg":"at most 15"}]',
        "error_type": "schema_validation_error"},
        request=httpx.Request("POST", "https://r0/x"))
    with pytest.raises(ClipRefused, match="at most 15"):
        video_client._raise_for(response, R0)


def test_a_429_carries_its_own_waiting_time():
    response = httpx.Response(429, headers={"retry-after-ms": "21000"},
                              request=httpx.Request("POST", "https://r0/x"))
    with pytest.raises(video_client._Throttled) as exc:
        video_client._raise_for(response, R0)
    assert exc.value.seconds == 21


@pytest.mark.parametrize("asked, got", [(1, 2), (7.4, 7), (15, 15), (40, 15), (0, 10), ("x", 10)])
def test_lengths_are_clamped_to_what_the_model_takes(asked, got):
    assert video_config.clamp_seconds(asked) == got

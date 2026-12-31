"""Async client for Fal MiniMax H3 Max on Azure AI Foundry.

The model is served behind each Foundry resource as a queue (measured 2026-12-31 on
five live deployments; Microsoft's page documents the same routes):

    submit  -> POST {endpoint}{MODEL_PATH}/{text|image|reference}-to-video -> {request_id}
    status  -> GET  {endpoint}{MODEL_PATH}/requests/{id}/status
    result  -> GET  {endpoint}{MODEL_PATH}/requests/{id}                   -> {video: {url}}
    video   -> GET  that url, WITH the api-key (401 without it)

Things that are not obvious and cost a test each:

* ``/v1/`` is part of the path; without it the answer is 400 ``unknown_model``. Auth is
  the ``api-key`` header; ``Authorization: Bearer <key>`` is a 401.
* ``prompt_expansion_mode`` is REQUIRED on Foundry. It is sent as "disabled": the
  expander rewrites timings and lines, and the agent wrote them on purpose.
* A job that was refused still ends COMPLETED. The refusal is the 422 body of the
  RESULT call, so a status check alone reads a refusal as a success.
* The quota is small (2 requests a minute per deployment as created). A 429 says when
  the slot frees (``retry-after-ms``), so a throttled resource is set aside until then
  and the clip goes to another one. That is not a failure and costs nothing.

A request id only exists on the resource that accepted it, so submit, status, result and
download stay on one resource. Nothing else is tied to it: the finished clip is plain
bytes, and the next clip of a sequence can be made by any resource in the pool. That is
the big difference from Sora 2 (retired 2026-11-02), where continuity meant "remix" and a
remix only worked where the first clip was made.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from dataclasses import dataclass, field

import httpx

from .. import costs
from . import video_config as config

logger = logging.getLogger("aismm.video")

MODEL_PATH = "/providers/falai/v1/minimax/h3-max"

_FAILURE_STATES = {"FAILED", "ERROR", "CANCELED", "CANCELLED"}
# Refusal types that are the provider's own trouble: another resource may well manage.
_PASSING_TYPES = {"internal_server_error", "generation_timeout", "downstream_service_error",
                  "downstream_service_unavailable", "no_media_generated"}
_POLL_SECONDS = 2.0            # a clip takes 6 to 20 seconds, so a slow poll doubles it
_MAX_POLL_ERRORS = 5           # network blips while polling must not lose a paid clip
_MAX_THROTTLE_WAIT = 240.0     # how long one clip may wait for a free slot in total


@dataclass(frozen=True)
class ClipRequest:
    """One clip to render. Pictures are JPEG bytes, voices MP3 bytes."""

    prompt: str
    seconds: float
    aspect_ratio: str = "9:16"
    first_frame: bytes | None = None                      # the clip STARTS on this picture
    images: tuple[bytes, ...] = field(default=())         # "Image 1", "Image 2", ... (max 9)
    voices: tuple[bytes, ...] = field(default=())         # "Audio 1", ... (max 3, 2 to 15 s)

    @property
    def route(self) -> str:
        if self.images or self.voices:
            return "reference-to-video"
        return "image-to-video" if self.first_frame else "text-to-video"

    def body(self, model: str) -> dict:
        out: dict = {"model": model, "prompt": self.prompt, "duration": self.seconds,
                     "resolution": config.resolution(), "prompt_expansion_mode": "disabled"}
        if self.first_frame:
            out["image_url"] = _data_uri(self.first_frame, "image/jpeg")
        if self.route != "image-to-video":        # there the canvas follows the picture
            out["aspect_ratio"] = self.aspect_ratio
        if self.images:
            out["reference_image_urls"] = [_data_uri(i, "image/jpeg") for i in self.images]
        if self.voices:
            out["reference_audio_urls"] = [_data_uri(v, "audio/mpeg") for v in self.voices]
        return out


class ClipRefused(RuntimeError):
    """The model looked at this request and said no. Every resource would answer the same."""

    def __init__(self, code: str, message: str, where: str = ""):
        super().__init__(f"{code}: {message}" + (f" (in {where})" if where else ""))
        self.code, self.message, self.where = code, message, where

    @property
    def about_input(self) -> bool:
        """Whether it is a supplied picture or voice, not the words of the prompt."""
        text = self.where.lower()
        return any(word in text for word in ("image", "audio", "video", "reference"))


class _Throttled(Exception):
    def __init__(self, seconds: float):
        super().__init__(f"rate limited for {seconds:.0f}s")
        self.seconds = seconds


def _data_uri(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def load_picture(asset_path: str) -> tuple[bytes | None, str]:
    """``(jpeg_bytes, note)`` for a picture the agent chose.

    Returns ``(None, why)`` when it cannot be used, so the caller can say so instead of
    failing the whole clip. The agent does not have to know the model's size limits.
    """
    from .. import media
    from ..assets import exists as asset_exists
    from ..assets import read_bytes

    path = (asset_path or "").strip()
    if not path:
        return None, ""
    if not asset_exists(path):
        return None, (f"No asset at {path}. Pass an asset_path from save_media, "
                      f"generate_image or a reference attachment.")
    try:
        data = read_bytes(path)
    except Exception as exc:  # noqa: BLE001
        return None, f"Could not read {path}: {exc}"
    if data[4:8] == b"ftyp" or path.lower().endswith((".mp4", ".mov", ".webm")):
        return None, "A reference must be an image, not a video."
    try:
        return media.reference_jpeg(data), ""
    except Exception as exc:  # noqa: BLE001
        return None, f"Could not prepare {path} as a reference: {exc}"


def format_http_error(exc: httpx.HTTPStatusError) -> str:
    """An actionable message from an error response (status + body).

    httpx's own message stops at the status line, but the reason a resource refused the
    job is in the response body, which is exactly what you need when one endpoint in the
    pool starts failing. So keep the body (truncated).
    """
    resp = exc.response
    if resp is None:
        return str(exc)
    req = resp.request
    where = f"{req.method} {req.url}" if req is not None else ""
    return f"HTTP {resp.status_code} {resp.reason_phrase} ({where}): {_response_body(resp)[:800]}"


# A failure no retry can fix: the pool member is MISCONFIGURED, not busy. A three-day
# outage once came from two of them side by side (a rotated key on one resource, no
# deployment on the other), and the log only ever showed the last of the two.
def _permanent_reason(status: int | None, body: str, resource: dict) -> str:
    """Why this resource can NEVER serve the model, or ``""`` if the failure may pass."""
    low = (body or "").lower()
    if status in (401, 403):
        return ("its api-key is rejected: the key has been rotated, or it belongs "
                "to a different resource")
    if "wrong_deployment_name" in low or (status == 404 and "deployment" in low):
        return (f"it has no {resource.get('model')!r} deployment. Deploy that model there, "
                f"or point this entry at the deployment name it does have")
    if status == 404 or "unknown_model" in low:
        return "it does not serve the MiniMax H3 Max video API at this endpoint"
    return ""


def _response_body(resp) -> str:
    try:
        return resp.text or ""
    except Exception:  # noqa: BLE001 - body is best-effort diagnostics
        return ""


def _url(resource: dict, suffix: str) -> str:
    return f"{resource['endpoint'].rstrip('/')}{MODEL_PATH}{suffix}"


def _headers(resource: dict) -> dict:
    return {"api-key": resource["key"]}


def _host(resource: dict) -> str:
    return resource.get("endpoint", "").split("://", 1)[-1].split("/", 1)[0]


def _refusal(resp) -> ClipRefused | None:
    """The model's own reason from a 400/422 body, or ``None`` when it is not one.

    ``detail`` is a list on the result call and a JSON *string* of that list on submit.
    """
    try:
        payload = resp.json()
        detail = payload.get("detail")
        if isinstance(detail, str) and detail.lstrip().startswith("["):
            detail = json.loads(detail)
    except Exception:  # noqa: BLE001 - not the shape we know: let the HTTP error speak
        return None
    if isinstance(detail, str) and detail:
        return ClipRefused(str(payload.get("error_type") or "refused"), detail)
    if not isinstance(detail, list) or not detail or not isinstance(detail[0], dict):
        return None
    first = detail[0]
    where = ".".join(str(part) for part in first.get("loc") or [] if part != "body")
    return ClipRefused(str(first.get("type") or "refused"), str(first.get("msg") or ""), where)


def _raise_for(resp, resource: dict) -> None:
    """Turn an error answer into the exception that says what to do about it."""
    if resp.status_code < 400:
        return
    if resp.status_code == 429:
        raise _Throttled(_retry_after(resp))
    if resp.status_code in (400, 422) and not _permanent_reason(
            resp.status_code, _response_body(resp), resource):
        refusal = _refusal(resp)
        if refusal is not None:
            if refusal.code in _PASSING_TYPES:
                raise RuntimeError(str(refusal))
            raise refusal
    resp.raise_for_status()


def _retry_after(resp) -> float:
    for header, scale in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        try:
            return min(max(float(resp.headers[header]) / scale, 1.0), 120.0)
        except (KeyError, ValueError):
            continue
    return 30.0


async def _await_result(client: httpx.AsyncClient, resource: dict, request_id: str) -> str:
    """Poll until the job ends, then return the video's URL (or raise its refusal)."""
    deadline = time.monotonic() + config.job_timeout_seconds()
    errors = 0
    while time.monotonic() < deadline:
        await asyncio.sleep(_POLL_SECONDS)
        try:
            resp = await client.get(_url(resource, f"/requests/{request_id}/status"),
                                    headers=_headers(resource))
            _raise_for(resp, resource)
            status = str(resp.json().get("status") or "").upper()
        except _Throttled as exc:
            await asyncio.sleep(exc.seconds)
            continue
        except (httpx.HTTPError, ValueError) as exc:
            errors += 1
            if errors >= _MAX_POLL_ERRORS:
                raise
            logger.info("Status check of %s failed (%s), asking again", request_id, exc)
            continue
        if status in _FAILURE_STATES:
            raise RuntimeError(f"video job {request_id} {status}: {_response_body(resp)[:400]}")
        if status == "COMPLETED":
            resp = await client.get(_url(resource, f"/requests/{request_id}"),
                                    headers=_headers(resource))
            _raise_for(resp, resource)
            url = ((resp.json().get("video") or {}).get("url") or "")
            if not url:
                raise RuntimeError(f"video job {request_id} completed without a video")
            return url
    raise TimeoutError(f"video job {request_id} timed out after "
                       f"{config.job_timeout_seconds():.0f}s")


async def create_clip(resource: dict, request: ClipRequest) -> bytes:
    """submit -> poll -> download on ``resource``. Returns the MP4 bytes."""
    logger.info("Video clip on %s (%s, %ss, %s, %d picture(s), %d voice(s))",
                _host(resource), request.route, request.seconds, config.resolution(),
                len(request.images) + bool(request.first_frame), len(request.voices))
    async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=20)) as client:
        resp = await client.post(_url(resource, f"/{request.route}"),
                                 headers=_headers(resource), json=request.body(resource["model"]))
        _raise_for(resp, resource)
        url = await _await_result(client, resource, resp.json()["request_id"])
        # The key goes to the resource it belongs to and nowhere else, whatever host the
        # answer names.
        same_host = httpx.URL(url).host == httpx.URL(resource["endpoint"]).host
        resp = await client.get(url, headers=_headers(resource) if same_host else {})
        resp.raise_for_status()
        return resp.content


def _pool_failure_message(failures: dict[str, str], unusable: dict[str, str]) -> str:
    """Name what EVERY resource answered, not just the last one to answer.

    Reporting only the last failure is how two different misconfigurations read, for
    three days, as one problem, and the wrong one to go and fix.
    """
    lines, shown = [], []
    for resource in config.pool():
        endpoint = resource["endpoint"]
        said = failures.get(endpoint) or unusable.get(endpoint)
        if said:
            shown.append(endpoint)
            lines.append(f"  - {_host(resource)}: {said[:400]}")
    if not lines:
        return "Video generation failed and no resource in the pool answered."
    verdict = (
        "Every resource in the pool is misconfigured, so this will fail the same way "
        "on the next run. Fix the pool rather than retrying."
        if all(endpoint in unusable for endpoint in shown) else
        "At least one of these may be temporary; the rest are configuration."
    )
    return (f"Video generation failed on all {len(lines)} resource(s) tried:\n"
            + "\n".join(lines) + f"\n{verdict} Check the video connection this instruction "
            "uses (or AZURE_VIDEO_ENDPOINTS / AZURE_VIDEO_KEYS / AZURE_VIDEO_MODEL) with: "
            "python scripts/smoke_video.py --check")


# The last skip-set reported, so the log says it when it CHANGES rather than once per
# clip: an eight-clip sequence would otherwise repeat the same paragraph eight times.
_reported_skips: set[str] = set()


def _report_skips(remembered: dict[str, str]) -> None:
    """Say which resources the pool is routing around, when that changes.

    A pool quietly skipping its dead members looks identical in a log to a pool that only
    ever had one member, which once read as "load balancing isn't working".
    """
    global _reported_skips
    current = set(remembered)
    if current == _reported_skips:
        return
    _reported_skips = current
    if not current:
        logger.info("Video pool: every resource is healthy again")
        return
    logger.info("Video pool: %d resource(s) healthy; routing around %s",
                max(len(config.pool()) - len(current), 0),
                "; ".join(f"{e.split('://')[-1]} ({why[:90]})"
                          for e, why in remembered.items()))


async def create_clip_with_failover(
    request: ClipRequest, *, max_attempts: int | None = None,
    unusable: dict[str, str] | None = None,
) -> tuple[bytes, dict]:
    """Render one clip, moving to a DIFFERENT resource on each failure.

    The load-balancing entry point: each attempt takes the next resource round-robin and
    leaves out the endpoints that already failed *this* clip, so one dead resource can't
    use up every attempt. A 429 is not a failure: that resource is set aside until its
    slot frees, another takes the clip, and only when all are busy does the clip wait.
    :class:`ClipRefused` goes straight to the caller, since every resource runs the same
    model and would refuse the same request.

    ``unusable`` maps endpoint -> why it can never serve the model. Pass ONE dict for a
    whole sequence, so a resource the first clip proved dead is not asked again; it is
    still NAMED in the final error. The verdict is also kept in ``video_config``'s health
    memory so the next RUN starts knowing it. That memory is deliberately not merged into
    ``unusable``: it is a guess about a resource nobody called this run, and as a hard skip
    it made a pool of stale-bad members fail without a single call.

    Returns ``(mp4_bytes, resource)``.
    """
    attempts = max_attempts or config.max_attempts()
    known = unusable if unusable is not None else {}
    failures: dict[str, str] = {}
    tried: set[str] = set()
    waited = 0.0
    _report_skips(config.known_unusable())
    while len(tried) < attempts:
        spent = tried | set(known)
        left = [r for r in config.pool() if r["endpoint"] not in spent]
        if not left:
            break   # every resource has already answered; asking again is free of hope
        resource = config.next_resource(exclude_endpoints=spent)
        pause = config.busy_seconds(resource)
        if pause:                               # next_resource prefers a free one: all are busy
            if waited >= _MAX_THROTTLE_WAIT:
                failures[resource["endpoint"]] = "rate limited (HTTP 429) for minutes"
                break
            logger.info("Video pool: every resource is at its rate limit, waiting %.0fs", pause)
            await asyncio.sleep(pause)
            waited += pause
            continue
        try:
            mp4 = await create_clip(resource, request)
            config.mark_healthy(resource)
            costs.add_video(resource["model"], request.seconds, config.resolution())
            if tried:
                logger.info("Video clip succeeded on %s after %d failed attempt(s)",
                            _host(resource), len(tried))
            return mp4, resource
        except _Throttled as exc:
            config.mark_busy(resource, exc.seconds)
            continue
        except ClipRefused:
            config.mark_healthy(resource)       # it answered; the request is the problem
            raise
        except httpx.HTTPStatusError as exc:
            detail = format_http_error(exc)
            reason = _permanent_reason(exc.response.status_code, _response_body(exc.response),
                                       resource)
        except Exception as exc:  # noqa: BLE001 - network/timeout/etc: try elsewhere
            detail, reason = f"{type(exc).__name__}: {exc}", ""
        tried.add(resource["endpoint"])
        failures[resource["endpoint"]] = f"{reason} ({detail})" if reason else detail
        if reason:
            known[resource["endpoint"]] = f"{reason} ({detail})"
            config.mark_unusable(resource, f"{reason} ({detail})")
        logger.warning("Video clip failed (attempt %d/%d on %s): %s",
                       len(tried), attempts, _host(resource),
                       failures[resource["endpoint"]][:400])
    raise RuntimeError(_pool_failure_message(failures, known))


# The deployments listing is the free way to tell a resource that can serve the model from
# one that merely accepts the key: it creates no job. It lives on the OLD data-plane
# surface, hence the pinned api-version; newer ones answer 404. A create with a bad
# parameter is NOT a probe: parameters are checked before the deployment name.
_DEPLOYMENTS_API_VERSION = "2022-12-01"


async def check_resource(resource: dict) -> dict:
    """Can this resource serve the model? Creates no job and bills nothing.

    Returns ``{endpoint, host, model, ok, detail}``. It separates a refused key, a model
    that is not deployed, and a healthy resource: three different fixes that look the same
    from a run log.
    """
    out = {"endpoint": resource["endpoint"], "host": _host(resource),
           "model": resource.get("model", ""), "ok": False, "detail": ""}
    url = (f"{resource['endpoint'].rstrip('/')}/openai/deployments"
           f"?api-version={_DEPLOYMENTS_API_VERSION}")
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url, headers=_headers(resource))
    except Exception as exc:  # noqa: BLE001 - a check must not raise
        out["detail"] = f"unreachable: {type(exc).__name__}: {exc}"
        return out
    if resp.status_code in (401, 403):
        out["detail"] = _permanent_reason(resp.status_code, "", resource)
        return out
    if resp.status_code != 200:
        out["detail"] = f"HTTP {resp.status_code}: {_response_body(resp)[:200]}"
        return out
    try:
        deployments = {d.get("id") or "": d for d in (resp.json().get("data") or [])}
    except Exception as exc:  # noqa: BLE001
        out["detail"] = f"could not read the deployment list: {exc}"
        return out
    if out["model"] not in deployments:
        names = ", ".join(n for n in sorted(deployments) if n) or "nothing deployed"
        out["detail"] = f"no {out['model']!r} deployment, this resource has: {names}"
        return out
    # The deployment existing is not enough. When Azure retired sora-2 every deployment
    # stayed in the list with status "failed", and this check kept saying "deployed"
    # while every create failed.
    status = str(deployments[out["model"]].get("status") or "").lower()
    if status and status != "succeeded":
        out["detail"] = (f"{out['model']} is deployed but Azure reports its status as "
                         f"{status!r}: it cannot serve requests. A retired model shows up "
                         f"like this; check the model's retirement date in Azure AI Foundry")
        return out
    out["ok"] = True
    out["detail"] = f"{out['model']} is deployed"
    return out


async def check_pool() -> list[dict]:
    """Run :func:`check_resource` over the active pool, concurrently."""
    return list(await asyncio.gather(*(check_resource(r) for r in config.pool())))

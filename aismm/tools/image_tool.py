"""``generate_image`` / ``edit_image`` — Azure image generation as agent tools.

Uses a separate Azure resource (the ``AZURE_OPENAI_*_DALLE`` split, mirroring
ComicBook's ``getimage.py``). Disables itself when the image resource is unset.

The full option surface is exposed to the agent, because "make an image" is not
one decision: size and aspect ratio depend on the target platform, quality trades
latency against fidelity, and format matters (Instagram wants JPEG).

**Model differences that bite** — the configured deployment decides:

* ``gpt-image-2`` takes arbitrary sizes (each edge a multiple of 16, aspect ratio
  ≤ 3:1) plus 1K/2K/4K presets, always processes reference images at high
  fidelity, and **rejects ``input_fidelity`` outright** — so it is never sent.
  It also does not support transparent backgrounds.
* ``gpt-image-2.5`` (``-sunburst``) shares image-2's size rules, but adds the
  ``xhigh`` and ``max`` quality tiers and supports transparent backgrounds again.
  ``is_gpt_image_2`` matches it (a substring test), so every rule keyed on
  "image-2" must decide explicitly whether 2.5 is the exception.
* ``gpt-image-1`` supports transparency and ``input_fidelity``, and only a fixed
  set of sizes.
* The image-2 family rejects ``webp`` output (400, the whole call fails), so it
  is sent as ``png`` there.

All of the above was measured against a live deployment, not taken from the API's
error text: 2.5's 400 for an invalid quality still lists only low/medium/high/auto.

Reference images go through the **edits** endpoint (up to 16). Referring to them
as "image 1", "image 2" in the prompt is what steers which is used for what —
that guidance is in the tool docstring so the model actually does it.
"""
from __future__ import annotations

import base64
import hashlib
import asyncio
import io
import logging

from agents import function_tool
from openai import APIConnectionError, APITimeoutError, AsyncAzureOpenAI

from ..assets import public_url, read_bytes, save_bytes
from ..async_clients import ClientCache
from ..config import ImageSettings, settings
from .registry import register_tool

logger = logging.getLogger("aismm.tools.image")

# Per-orientation defaults. gpt-image-2 accepts arbitrary sizes, but these are
# the platform-sensible ones and are valid for gpt-image-1 too.
SIZE_PRESETS = {
    "portrait": "1024x1536",
    "landscape": "1536x1024",
    "square": "1024x1024",
    # gpt-image-2 named presets
    "1k": "1024x1024",
    "2k": "2048x2048",
    "4k": "3840x2160",
    "auto": "auto",
}
QUALITIES = {"auto", "low", "medium", "high", "xhigh", "max"}
# Only gpt-image-2.5 has these; anywhere else they fall back to "high" rather than
# failing the call (gpt-image-2 answers "does not support quality 'xhigh'").
EXTENDED_QUALITIES = {"xhigh", "max"}
FORMATS = {"png", "jpeg", "jpg", "webp"}
MAX_REFERENCE_IMAGES = 16
_MAX_RATIO = 3.0

# --- failures, and what each one needs --------------------------------------- #
# Three kinds of failure need three different answers, and treating them alike is
# what failed two "Sahar Psychologist Disorders" runs:
#   * a SAFETY refusal is about the prompt. Retrying it unchanged costs a call and
#     gets the same answer, so it never counts against the service; the agent
#     gets advice on how to depict the subject safely instead.
#   * a gateway TIMEOUT ("500 - The request timed out" from APIM) comes from slow
#     high-quality renders. The SDK used to retry it twice, tripling the wait
#     (one run: 793 s, three parallel calls each timing out three times), and
#     then the circuit breaker refused even the agent's calm single retry. Now it
#     is retried ONCE at medium quality, which renders in a fraction of the time.
#   * anything else transient (429, 502, 503, a dropped connection) is retried
#     once as it was.
_SAFETY_MARKERS = ("safety system", "moderation_blocked", "content_policy_violation",
                   "content policy", "responsibleaipolicyviolation", "content_filter")
_TIMEOUT_MARKERS = ("timed out", "timeout", "gateway time")
_SLOW_QUALITIES = {"high", "xhigh", "max", "auto"}
_FALLBACK_QUALITY = "medium"
_TRANSIENT_STATUSES = {429, 500, 502, 503, 504}
_RETRY_PAUSE_SECONDS = 3.0
#: Images rendered at once in one run. Three high-quality renders in parallel is
#: what made the gateway time out; two keeps a carousel quick without that.
MAX_PARALLEL_IMAGES = 2
#: Safety refusals in one run before the tool stops offering photographs at all.
MAX_SAFETY_REFUSALS = 3

SAFETY_ADVICE = (
    "The image service's safety system refused this picture (usually the OUTPUT was "
    "blocked, so the same idea in other words is refused again). Change WHAT is "
    "shown, not just the wording. For health, mental-health and other sensitive "
    "subjects: never show a child or teenager as the one who is unwell, frightened "
    "or struggling; show an adult, or tell it through a symbol, objects, hands, a "
    "place or a metaphor (a closed door, a muted speaker, a quiet chair in a busy "
    "room). Keep it calm and dignified: no visible injury, self-harm, extreme "
    "thinness, vomiting, weapons or crisis scenes, no distress on a face. Supportive "
    "moments (a conversation, a therapy room, a hand on a shoulder) are fine. If the "
    "brief asks for a realistic photo, a respectful realistic photo of an adult or "
    "of a symbolic scene still meets it."
)

STUCK_PROMPT_ADVICE = (
    "This picture timed out twice while other images rendered fine this run, so the "
    "service is up and the problem is THIS picture. A realistic photo of a child on a "
    "health or mental-health topic is what has done this before: the service holds it "
    "for review until the gateway gives up, and the same scene in other words hangs "
    "again. Do not resend it. " + SAFETY_ADVICE.split("(usually the OUTPUT was "
    "blocked, so the same idea in other words is refused again). ", 1)[-1]
)


def failure_kind(exc: Exception) -> str:
    """``safety``, ``timeout``, ``transient`` or ``other`` for one failed call."""
    text = str(exc).lower()
    if any(marker in text for marker in _SAFETY_MARKERS):
        return "safety"
    status = getattr(exc, "status_code", None)
    if isinstance(exc, APITimeoutError) or status in (408, 504) or (
            status in _TRANSIENT_STATUSES and any(m in text for m in _TIMEOUT_MARKERS)):
        return "timeout"
    if isinstance(exc, APIConnectionError) or status in _TRANSIENT_STATUSES:
        return "transient"
    return "other"


def is_gpt_image_2(model: str) -> bool:
    """The image-2 FAMILY — also true for gpt-image-2.5."""
    return "gpt-image-2" in (model or "").lower()


def is_gpt_image_2_5(model: str) -> bool:
    return "gpt-image-2.5" in (model or "").lower()


def supports_transparency(model: str) -> bool:
    return not is_gpt_image_2(model) or is_gpt_image_2_5(model)


def resolve_size(size: str, orientation: str, model: str) -> tuple[str, str]:
    """Return ``(size, note)`` — a size the API will accept, plus any adjustment.

    Custom sizes are validated against gpt-image-2's rules (edges a multiple of
    16, aspect ratio at most 3:1) rather than sent blind, because the API error
    for a bad size says nothing about which rule was broken.
    """
    requested = (size or "").strip().lower()
    if not requested:
        return SIZE_PRESETS.get((orientation or "square").lower(), SIZE_PRESETS["square"]), ""
    if requested in SIZE_PRESETS:
        return SIZE_PRESETS[requested], ""
    if "x" not in requested:
        return SIZE_PRESETS["square"], f"{size!r} is not a size; used 1024x1024"

    try:
        width, height = (int(part) for part in requested.split("x", 1))
    except ValueError:
        return SIZE_PRESETS["square"], f"{size!r} is not a size; used 1024x1024"

    if not is_gpt_image_2(model):
        # gpt-image-1 only accepts its fixed set.
        if requested not in {"1024x1024", "1024x1536", "1536x1024"}:
            return (SIZE_PRESETS["square"],
                    f"{model} only accepts 1024x1024 / 1024x1536 / 1536x1024; used 1024x1024")
        return requested, ""

    notes = []
    if width % 16 or height % 16:
        width, height = max(round(width / 16) * 16, 16), max(round(height / 16) * 16, 16)
        notes.append("rounded each edge to a multiple of 16")
    ratio = max(width, height) / max(min(width, height), 1)
    if ratio > _MAX_RATIO:
        if width > height:
            width = int(height * _MAX_RATIO) // 16 * 16
        else:
            height = int(width * _MAX_RATIO) // 16 * 16
        notes.append(f"clamped the aspect ratio to {_MAX_RATIO:g}:1")
    return f"{width}x{height}", "; ".join(notes)


# One client per distinct image connection, keyed by a fingerprint (secret
# hashed, never stored raw) so concurrent runs with DIFFERENT image configs never
# clobber each other — the same rationale as ``llm.build_model_for``'s cache. A
# per-instruction ``ImageSettings`` arrives on ``state["image_settings"]``.
#
# The EVENT LOOP is the other half of the key (``async_clients``): a plain dict here
# handed run N+1 a client whose pooled sockets belonged to run N's closed loop, which
# is "Event loop is closed" out of the first image call.
_clients = ClientCache("image")


def _image_fingerprint(img: ImageSettings) -> str:
    secret = hashlib.sha256((img.api_key or "").encode()).hexdigest()[:16]
    return "|".join([img.endpoint, img.api_version, img.model, secret])


def _client_for(img: ImageSettings) -> AsyncAzureOpenAI:
    def build() -> AsyncAzureOpenAI:
        return AsyncAzureOpenAI(
            api_key=img.api_key,
            api_version=img.api_version,
            azure_endpoint=img.endpoint,
            timeout=600.0,
            # Retries are decided below, per kind of failure. The SDK's own two
            # retries tripled every gateway timeout.
            max_retries=0,
        )

    return _clients.get(_image_fingerprint(img), build)


def _build_kwargs(*, model: str, size: str, quality: str, output_format: str,
                  background: str, compression: int | None) -> tuple[dict, list[str]]:
    """Return ``(kwargs, notes)``; each note tells the agent what was substituted."""
    kwargs: dict = {"model": model, "size": size, "n": 1}
    notes: list[str] = []
    quality = (quality or "").lower()
    if quality in EXTENDED_QUALITIES and not is_gpt_image_2_5(model):
        notes.append(f"{model} has no {quality!r} quality; used 'high'")
        quality = "high"
    if quality in QUALITIES and quality != "auto":
        kwargs["quality"] = quality
    fmt = (output_format or "").lower().replace("jpg", "jpeg")
    if fmt == "webp" and is_gpt_image_2(model):
        # The image-2 family accepts only png/jpeg; webp fails the whole call.
        notes.append(f"{model} cannot output webp; used png")
        fmt = "png"
    if fmt in {"png", "jpeg", "webp"}:
        kwargs["output_format"] = fmt
        if compression and fmt in {"jpeg", "webp"}:
            kwargs["output_compression"] = max(1, min(int(compression), 100))
    if background in {"transparent", "opaque"}:
        if background == "transparent" and not supports_transparency(model):
            # gpt-image-2 rejects it; asking anyway fails the whole call.
            logger.info("Ignoring background=transparent — %s does not support it", model)
            notes.append(f"{model} has no transparent background; left it opaque")
        else:
            kwargs["background"] = background
    return kwargs, notes


async def perform_generate_image(
    state: dict, prompt: str, *, orientation: str = "square", size: str = "",
    quality: str = "auto", output_format: str = "png", background: str = "",
    compression: int | None = None, reference_asset_paths: list[str] | None = None,
) -> dict:
    """Generate (or edit, when references are given) one image. Extracted for tests."""
    img = state.get("image_settings") or settings.image
    model = img.model
    resolved_size, size_note = resolve_size(size, orientation, model)
    kwargs, option_notes = _build_kwargs(model=model, size=resolved_size, quality=quality,
                                         output_format=output_format, background=background,
                                         compression=compression)
    note = "; ".join(n for n in [size_note, *option_notes] if n)
    references = [p for p in (reference_asset_paths or []) if p][:MAX_REFERENCE_IMAGES]

    async def call(options: dict):
        if references:
            files = []
            for index, path in enumerate(references, start=1):
                stream = io.BytesIO(read_bytes(path))
                stream.name = f"image{index}.png"    # the SDK needs a filename
                files.append(stream)
            logger.info("Editing with %d reference image(s): %s", len(files), options)
            return await _client_for(img).images.edit(image=files, prompt=prompt, **options)
        logger.info("Generating image: %s", options)
        return await _client_for(img).images.generate(prompt=prompt, **options)

    slots = state.setdefault("_image_slots", asyncio.Semaphore(MAX_PARALLEL_IMAGES))
    async with slots:
        try:
            response = await call(kwargs)
        except Exception as exc:  # noqa: BLE001
            kind = failure_kind(exc)
            retry = None
            if kind == "timeout" and kwargs.get("quality", "auto") in _SLOW_QUALITIES:
                retry = {**kwargs, "quality": _FALLBACK_QUALITY}
                retry_note = (f"the image service timed out at quality "
                              f"{kwargs.get('quality', 'auto')!r}; rendered at "
                              f"{_FALLBACK_QUALITY!r} instead")
            elif kind in ("timeout", "transient"):
                retry, retry_note = dict(kwargs), ""
                await asyncio.sleep(_RETRY_PAUSE_SECONDS)
            if retry is None:
                return _failure(state, kwargs, exc, kind)
            logger.warning("generate_image %s (%s): %s; retrying once with %s",
                           kind, kwargs, _short(exc), retry)
            try:
                response = await call(retry)
            except Exception as again:  # noqa: BLE001
                return _failure(state, retry, again, failure_kind(again))
            kwargs = retry
            if retry_note:
                note = "; ".join(n for n in [note, retry_note] if n)
    try:
        data = base64.b64decode(response.data[0].b64_json)
    except Exception as exc:  # noqa: BLE001
        return _failure(state, kwargs, exc, "other")

    state["image_successes"] = state.get("image_successes", 0) + 1
    ext = kwargs.get("output_format", "png")
    path = save_bytes(data, "jpg" if ext == "jpeg" else ext)
    asset = {"path": path, "kind": "image", "public_url": public_url(path),
             "size": resolved_size, "references": references}
    state.setdefault("assets", []).append(asset)
    result = {"asset_path": path, "public_url": asset["public_url"], "kind": "image",
              "size": resolved_size, "bytes": len(data)}
    if note:
        result["adjustment"] = note
    return result


def _short(exc: Exception) -> str:
    return " ".join(str(exc).split())[:300]


def _failure(state: dict, kwargs: dict, exc: Exception, kind: str) -> dict:
    """Record one failed image and tell the agent what to do about THIS kind of failure."""
    logger.warning("generate_image failed [%s] (%s): %s", kind, kwargs, _short(exc))
    if kind == "safety":
        # About the prompt, not the service: never trips the circuit breaker.
        refusals = state["image_safety_refusals"] = state.get("image_safety_refusals", 0) + 1
        return {"error": "image_safety_rejected", "message": _short(exc),
                "advice": SAFETY_ADVICE, "refusals_this_run": refusals}
    if kind == "timeout" and state.get("image_successes", 0):
        # Other images rendered this run, so the service works and this PICTURE is
        # what hangs. Observed on "Sahar Psychologist Disorders" (2026-11-20 and
        # 11-23): every realistic photo of a child timed out at the gateway (two
        # 230s cut-offs each) while the infographics beside them rendered in under
        # 80s. Counted with the safety refusals, never toward the outage breaker,
        # which would stop the agent making the safer picture instead.
        refusals = state["image_safety_refusals"] = state.get("image_safety_refusals", 0) + 1
        return {"error": "image_prompt_timed_out", "message": _short(exc),
                "advice": STUCK_PROMPT_ADVICE, "refusals_this_run": refusals}
    state["image_failures"] = state.get("image_failures", 0) + 1
    return {"error": "image_generation_failed", "message": _short(exc), "kind": kind}


def _make_generate_image(state: dict):
    # The per-instruction image connection (or the .env default) decides whether
    # this tool exists for the run — an unconfigured connection just disables it.
    if not (state.get("image_settings") or settings.image).enabled:
        return None

    @function_tool
    async def generate_image(
        prompt: str,
        orientation: str = "square",
        size: str = "",
        quality: str = "auto",
        output_format: str = "png",
        background: str = "",
        reference_asset_paths: list[str] | None = None,
    ) -> dict:
        """Generate a still image, optionally guided by reference images.

        Args:
            prompt: What to draw. When you pass references, name them in the
                prompt — "keep the character from image 1, use the background of
                image 2" — that is how you control which reference does what.
            orientation: "portrait" (9:16-ish), "landscape", or "square". Ignored
                when ``size`` is given.
            size: Optional explicit size. Presets: "1k", "2k", "4k", or
                "WIDTHxHEIGHT" (e.g. "1440x1800"). Each edge is rounded to a
                multiple of 16 and the aspect ratio clamped to 3:1 if needed;
                the reply tells you when that happened.
            quality: "auto" (default), "low" (fast), "medium", or "high". On
                gpt-image-2.5 also "xhigh" and "max" — finer detail, but slower
                and several times the cost; reserve them for a hero image. On
                other models they become "high".
            output_format: "png" (default), "jpeg", or "webp". Prefer "jpeg" for
                Instagram — it only accepts JPEG, and it is converted anyway.
                gpt-image-2 / 2.5 cannot output webp; it becomes "png" there.
            background: "opaque" or "transparent". Transparency is unavailable on
                gpt-image-2 (it stays opaque there rather than failing the call);
                gpt-image-1 and gpt-image-2.5 support it.
            reference_asset_paths: Up to 16 asset paths (from ``save_media`` or an
                earlier ``generate_image``) to guide the result — use this to keep
                a character, product or style consistent across posts.

                Unlike video generation, this accepts references containing
                PEOPLE, so it is how you keep a character or product consistent
                across still posts — reuse the same asset_path, and record it in
                memory so the next run reuses it rather than inventing a new one.

                Painting a video's opening frames here works only for a
                stylised NON-HUMAN cast — cartoon animals, toys, shapes. Sora
                rejects a reference image with a human face whoever made it, so
                for people the money is wasted and video consistency comes from
                the sequence's own `style` block plus continuity="remix". Note a
                shot given its own picture is not remix-chained, so either every
                shot gets one (all derived from the SAME sheet) or none do.

        SENSITIVE SUBJECTS (health, mental health, disorders, grief, abuse): the
        image service refuses a picture of a child or teenager who is unwell,
        frightened or struggling, and any graphic symptom, even when the topic
        is a childhood condition. Show an adult, or tell it through objects,
        hands, a place or a metaphor, calm and dignified. A refusal comes back
        as ``image_safety_rejected`` with advice: change what is shown, not just
        the words, because the same picture in other words is refused again.
        Such a picture can also just hang: ``image_prompt_timed_out`` means the
        service works (other images rendered) and this scene is the problem.

        Returns ``asset_path`` and ``public_url`` to pass to ``publish``.
        """
        if state.get("image_failures", 0) >= 2:
            return {"error": "image_circuit_open",
                    "message": "Image generation failed repeatedly this run; proceed without it."}
        if state.get("image_safety_refusals", 0) >= MAX_SAFETY_REFUSALS:
            return {"error": "image_safety_limit",
                    "message": (f"The safety system refused {MAX_SAFETY_REFUSALS} pictures this "
                                "run. Stop asking for this kind of scene: use a symbolic or "
                                "typographic image (objects, a place, text on a calm "
                                "background) or report_failure."),
                    "advice": SAFETY_ADVICE}
        return await perform_generate_image(
            state, prompt, orientation=orientation, size=size, quality=quality,
            output_format=output_format, background=background,
            reference_asset_paths=reference_asset_paths)

    return generate_image


register_tool("generate_image", _make_generate_image)

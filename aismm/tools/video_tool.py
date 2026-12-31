"""``generate_video``: one clip as an agent tool.

Deterministic work only (no LLM calls inside the tool): it renders a clip, saves it to the
assets dir, records it on the run ``state``, and returns a reference the agent then passes
to ``publish``. Disables itself (factory returns ``None``) when no video resource is
configured.
"""
from __future__ import annotations

import asyncio
import logging

from agents import function_tool

from .. import hearing, media, video
from ..assets import public_url, save_bytes
from ..video_style import resolve_style, speech_check
from . import video_config
from .clip_prompt import build_clip_prompt, late_cuts, speech_problem, tag_lines
from .registry import register_tool
from .video_client import ClipRefused, ClipRequest, create_clip_with_failover, load_picture

logger = logging.getLogger("aismm.tools.video")

# Circuit breaker: stop hammering the model if it keeps failing within one run.
_MAX_VIDEO_FAILURES = 2

LOOK_ROLE = ("Image {n} shows the characters and the look of this scene: keep their design, "
             "clothes, colours and art style exactly, but do not show the picture itself, its "
             "borders, its panels or any writing in it.")
SHAPE_NOTE = ("{path} is too far from the clip's shape to open it, so it was used for the look "
              "only. Make opening pictures in the clip's own shape (9:16 or 16:9).")


async def perform_generate_video(state: dict, prompt: str, *, style: str = "", seconds: int = 10,
                                 orientation: str = "portrait", reference_asset_path: str = "",
                                 reference_use: str = "look") -> dict:
    """Render one clip and record it on the run state (extracted for testability)."""
    if state.get("video_failures", 0) >= _MAX_VIDEO_FAILURES:
        return {"error": "video_circuit_open",
                "message": "Video generation failed repeatedly this run; proceed without video."}
    aspect = video_config.aspect_ratio(orientation)
    length = video_config.clamp_seconds(seconds)
    late = late_cuts(prompt, length)
    if late:
        return {"error": "cut_past_the_end",
                "message": f"{', '.join(late)} is not inside a {length}s clip. Move the cut or "
                           f"make the clip longer. Nothing was rendered."}

    unsayable = speech_problem(prompt, length)
    if unsayable:
        return {"error": "speech_does_not_fit",
                "message": f"In this {length}s clip {unsayable}. Nothing was rendered."}

    picture, note = await asyncio.to_thread(load_picture, reference_asset_path)
    opening = None
    if picture and reference_use.strip().lower().startswith(("open", "first", "frame")):
        opening = await asyncio.to_thread(media.opening_frame, picture, aspect)
        if opening is None:
            note = SHAPE_NOTE.format(path=reference_asset_path)
    looks = (picture,) if picture and opening is None else ()
    request = ClipRequest(
        build_clip_prompt(prompt, style, pictures=[LOOK_ROLE.format(n=1)] if looks else None,
                          opens_on_picture=opening is not None),
        length, aspect, first_frame=opening, images=looks)
    try:
        mp4, _resource = await create_clip_with_failover(request)
    except ClipRefused as exc:
        # The model read the request and said no. That is a question for the agent, not a
        # broken service, so it does not count toward the circuit breaker.
        what = ("the picture: pass a different one, or none"
                if exc.about_input and picture else "the wording: rewrite the scene")
        logger.info("generate_video refused: %s", exc)
        return {"error": "video_refused", "reason": str(exc),
                "message": f"The video model refused {what}. Do not send the same thing again."}
    except Exception as exc:  # noqa: BLE001
        state["video_failures"] = state.get("video_failures", 0) + 1
        logger.warning("generate_video failed: %s", exc)
        return {"error": "video_generation_failed", "message": str(exc)}

    # The model sometimes fills a pause with invented words, and nobody can hear it but us.
    wrong = await asyncio.to_thread(hearing.problem_with, tag_lines(prompt), mp4)
    if not wrong:
        mp4 = await asyncio.to_thread(hearing.hush, tag_lines(prompt), mp4)
    elif wrong != hearing.UNCHECKED:
        logger.warning("generate_video: %s. Making the clip once more", wrong)
        try:
            mp4, _resource = await create_clip_with_failover(request)
            wrong = await asyncio.to_thread(hearing.problem_with, tag_lines(prompt), mp4)
            if wrong:
                mp4 = await asyncio.to_thread(hearing.hush, tag_lines(prompt), mp4)
                wrong = await asyncio.to_thread(hearing.problem_with, tag_lines(prompt), mp4)
        except Exception as exc:  # noqa: BLE001 - keep the first one and say what is wrong
            logger.warning("The second try failed: %s", exc)

    # Browsers stall part-way through a file whose index is at the end. Cheap (no
    # re-encode) and best effort: a failure returns the original bytes.
    real, size = float(length), ""
    if video.ffmpeg_available():
        mp4 = await asyncio.to_thread(video.ensure_faststart, mp4)
        real = round(await asyncio.to_thread(video.duration_seconds, mp4), 1) or real
        size = await asyncio.to_thread(video.frame_size, mp4)
    path = save_bytes(mp4, "mp4")
    asset = {"path": path, "kind": "video", "public_url": public_url(path),
             "seconds": real, "size": size}
    state.setdefault("assets", []).append(asset)
    result = {"asset_path": path, "public_url": asset["public_url"], "kind": "video",
              "duration_seconds": real, "size": size}
    if wrong:
        state.setdefault("bad_speech", set()).add(path)
        result["speech_warning"] = (
            f"Somebody listened to this clip twice and {wrong}. Do NOT publish it as it is. "
            f"Write a shorter, simpler line and make it again.")
    if reference_asset_path:
        result["reference_used"] = ("opening" if opening else "look" if picture else "none")
        if note:
            result["reference_note"] = note
    return result


def _make_generate_video(state: dict):
    if not video_config.enabled():
        return None

    @function_tool
    async def generate_video(prompt: str, seconds: int = 10, orientation: str = "portrait",
                             reference_asset_path: str = "", reference_use: str = "look",
                             wordless: bool = False) -> dict:
        """Make ONE video clip with sound, from 2 to 15 seconds.

        For anything longer use ``create_video_sequence``. One clip can already hold a few
        shots, so a video of 15 seconds or less belongs here.

        Args:
            prompt: In ENGLISH (only the words inside <d> tags are in the audience's
                language). The scene in full: who is in it (looks, clothes), where, what happens in
                order, what the camera does. Rules the model follows:
                - Cut inside the clip with ``[Shot 2] At 00:05.000, the camera cuts to ...``.
                  Without such a marker the clip is one continuous shot.
                - End with ``Sound: ...``: what is heard in the place, things only, no voices.
                  ``Music: ...`` after it, only if the brief wants music.
                - Speech: name the speaker, describe the voice, give them an ID, then the
                  exact words with their language: ``The woman with a warm, low voice (S1)
                  says: <d>[Italian] Buongiorno a tutti.</d>`` A narrator "says in an
                  off-screen voiceover".
                - No on-screen text, captions or logos: those go in the post caption.
            seconds: Any whole number from 2 to 15. Count about 2 words a second for speech.
            orientation: "portrait" (9:16, Reels/TikTok/Shorts), "landscape" (16:9,
                YouTube/X) or "square".
            reference_asset_path: A picture to build the clip from: an ``asset_path`` from
                ``save_media``, ``generate_image`` or a reference attachment. Pictures of
                people are fine. Use it instead of describing the picture in words.
            reference_use: "look" (default) keeps the characters and style of the picture in
                a newly staged scene. "opening" makes the clip START on that exact picture
                and animate it; the picture must have the clip's shape.
            wordless: Leave False. A clip needs a spoken line or a narrator, or it is refused
                before anything is rendered. Set True ONLY when the brief, the operator note
                or the Video style asks for no words; it is recorded on the run.

        Returns ``asset_path`` for ``publish`` and the real ``duration_seconds``.
        ``error="video_refused"`` means the model objected to the picture or the wording:
        change that and call again.
        """
        # The words have to be IN the scene: a style that only mentions a narrator gives them
        # nothing to say.
        # A Video style pinned on the instruction applies to single clips too: the
        # operator wrote it for every video of this instruction, not just sequences.
        style, _source, _note = resolve_style(state, "")
        refused = speech_check(state, [prompt], wordless)
        if refused:
            return refused
        result = await perform_generate_video(
            state, prompt, style=style, seconds=seconds, orientation=orientation,
            reference_asset_path=reference_asset_path, reference_use=reference_use)
        if style and result.get("asset_path"):
            result["style_source"] = "instruction"
        return result

    return generate_video


register_tool("generate_video", _make_generate_video)

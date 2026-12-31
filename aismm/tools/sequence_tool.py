"""``plan_video`` / ``plan_shot_timing`` / ``create_video_sequence``: longer videos.

The model (Fal MiniMax H3 Max) renders up to 15 seconds at a time, so a longer video is
several clips merged. The hard part is keeping them looking and sounding like one film.

**What changed from Sora 2.** Sora only held a cast together by *remixing* an earlier clip:
it refused pictures with faces, a remix copied its source's length and sound, every link
drifted, and everything had to happen in order on one resource. None of that applies here.
The model takes pictures of people, so continuity is simply SHOWING it the characters:

* ``cast_asset_paths``: a character sheet or photos, attached to EVERY clip.
* **The anchor clip.** Clip 1 renders first, and a still or two of it go with every later
  clip ("keep the characters and the style, not the framing or the place"). So a video
  with no character sheet still keeps its cast, and nothing drifts, because every clip is
  compared with the same picture instead of with the clip before it.
* ``reference_asset_paths``: one picture for one clip, for its look or as its first frame.
* ``scene_continuity="continue"``: the clip starts on the previous clip's last frame.
* **Voices.** A speaker with an ID, ``(S1)``, sounds the same in every clip: the first clip
  where only they speak is attached as a voice sample to the later ones.

**Clips render in parallel** once what they depend on exists, each on whichever resource is
free. A clip waits only for clip 1, for the clip it continues, and for its voice samples,
all of them EARLIER clips, so nothing can wait in a circle. Five clips take under a minute.

Every clip is measured afterwards and the real duration reported; the model adds up to
about half a second.
"""
from __future__ import annotations

import asyncio
import logging
import re

from agents import function_tool

from .. import hearing, media, video
from ..assets import public_url, read_bytes, save_bytes
from ..video_style import record_used_style, resolve_style, speech_check
from . import video_config
from .clip_prompt import (
    build_clip_prompt, late_cuts, plan_clip_lengths, plan_segments, speakers, speech_problem,
    tag_lines,
)
from .registry import register_tool
from .video_client import ClipRefused, ClipRequest, create_clip_with_failover, load_picture
from .video_tool import LOOK_ROLE, SHAPE_NOTE

logger = logging.getLogger("aismm.tools.sequence")

MAX_CLIPS = 12                      # 12 x 15s = 3 minutes, past any short-video limit
MAX_CAST = 4                        # pictures attached to every clip
# Stop only when failures look systemic (a dead pool). Below this a failed clip is
# skipped and the rest go on: one bad clip is a gap, not the end.
_MAX_CLIP_FAILURES = 3
_PARALLEL = 5                       # clips rendering at once, whatever the pool's size
_MAX_VOICES = 3                     # the model's limit per clip, 15 seconds in total
_VOICE_BUDGET = 14.0
_VOICE_SAMPLE = 4.0                 # users of the model report mumbling with longer ones

CAST_ROLE = ("Image {n} is a character reference: keep the design, face, clothes and colours of "
             "the characters exactly as in it. It is not a scene: do not show the picture "
             "itself, its layout, its panels or its background.")
ANCHOR_ROLE = ("Image {n} is a still from an earlier clip of this same film: keep its characters "
               "and art style exactly, but not its framing, place or action.")
VOICE_ROLE = ("Audio {n} is a sample of {who}'s voice from an earlier clip: match the voice only, "
              "never repeat its words, music or background sound.")


# The other arguments, sent as if they were scenes. A rehearsal did it: 3 real scenes, then
# "scene_seconds [15,15,15]", "portrait", "look", "ask", "false", each a clip to pay for.
_NOT_A_SCENE = re.compile(
    r"(?i)\s*(?:(?:portrait|landscape|square|look|opening|continue|ask|fallback|true|false|none|null)"
    r"\s*$|(?:scene_seconds|seconds_each|scene_continuity|orientation|style|cast_asset_paths|"
    r"reference_asset_paths|reference_use|rendered_asset_paths|on_reference_refused|wordless)\b"
    r"\s*[=:\[])")


def _per_clip(values, count: int, default=""):
    """``values`` cut or padded to exactly one entry per clip."""
    values = list(values or [])[:count]
    return values + [default] * (count - len(values))


class _Sequence:
    """One video being made: what each clip needs, and what has been rendered so far."""

    def __init__(self, scenes, style, lengths, aspect, continues, cast, own, opens,
                 on_refused):
        count = len(scenes)
        self.scenes, self.style, self.lengths, self.aspect = scenes, style, lengths, aspect
        self.continues, self.cast, self.own, self.opens = continues, cast, own, opens
        self.ask = on_refused != "fallback"
        self.clips: list[bytes | None] = [None] * count
        self.how: list[str] = [""] * count
        self.failed: dict[int, str] = {}
        self.refused_words = 0           # clips whose WORDING the model objected to
        self.refused_pictures: dict[int, str] = {}
        self.notes: list[str] = []
        self.bad_speech: dict[int, str] = {}   # clips that say something else, twice
        self.done = [asyncio.Event() for _ in scenes]
        self.slots = asyncio.Semaphore(_PARALLEL)
        # A resource one clip proved dead is not asked again by the others.
        self.unusable: dict[str, str] = {}
        self.anchors: list[bytes] | None = None
        self.anchor_lock = asyncio.Lock()
        self.voice_of: dict[str, int] = {}
        for index, scene in enumerate(scenes):
            who = speakers(scene)
            if len(who) == 1:
                self.voice_of.setdefault(who[0], index)

    def _voices_for(self, index: int) -> list[tuple[str, int]]:
        return [(who, self.voice_of[who]) for who in speakers(self.scenes[index])
                if self.voice_of.get(who, index) < index][:_MAX_VOICES]

    async def _anchor_stills(self) -> list[bytes]:
        """What clip 1 looks like. One still beside a cast picture, else two.

        Under a lock, and assigned only when complete: every later clip asks at the same
        moment, and the second one used to find a half-made (empty) list and go out with
        no pictures at all.
        """
        async with self.anchor_lock:
            if self.anchors is None:
                clip, stills = self.clips[0], []
                if clip is not None:
                    try:
                        length = await asyncio.to_thread(video.duration_seconds, clip) or 2.0
                        for spot in ((0.5,) if self.cast else (0.3, 0.8)):
                            stills.append(await asyncio.to_thread(video.extract_still, clip,
                                                                  length * spot))
                    except Exception as exc:  # noqa: BLE001 - an aid, never a reason to fail
                        logger.warning("Could not take stills of clip 1: %s", exc)
                self.anchors = stills
            return self.anchors

    async def _request(self, index: int, *, own: bool = True, derived: bool = True,
                       voices: bool = True) -> tuple:
        """``(ClipRequest, how)`` for a clip, from what exists by now."""
        first_frame, continues, images, roles, how = None, False, [], [], []
        if self.continues[index] and derived and self.clips[index - 1] is not None:
            try:
                first_frame = await asyncio.to_thread(video.extract_last_frame,
                                                      self.clips[index - 1])
                continues = True
                how.append(f"continues clip {index}")
            except Exception as exc:  # noqa: BLE001
                logger.warning("No last frame from clip %d: %s", index, exc)
        elif own and self.opens[index] is not None:
            first_frame = self.opens[index]
            how.append("opens on its picture")

        def attach(picture: bytes, role: str) -> None:
            images.append(picture)
            roles.append(role.format(n=len(images)))

        for picture in self.cast:
            attach(picture, CAST_ROLE)
        if self.cast:
            how.append("cast pictures")
        if own and self.own[index] is not None and self.opens[index] is None:
            attach(self.own[index], LOOK_ROLE)
            how.append("its picture")
        if index and derived:
            for still in await self._anchor_stills():
                attach(still, ANCHOR_ROLE)
            if self.anchors:
                how.append("stills of clip 1")
        samples = []
        if derived and voices:
            wanted = self._voices_for(index)
            for who, source in wanted:
                clip = self.clips[source]
                if clip is None:
                    continue
                length = min(_VOICE_BUDGET / len(wanted), _VOICE_SAMPLE, self.lengths[source])
                if length < 2:
                    continue
                try:
                    samples.append(await asyncio.to_thread(video.extract_voice, clip, length))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("No voice sample from clip %d: %s", source + 1, exc)
                    continue
                roles.append(VOICE_ROLE.format(n=len(samples), who=who))
                how.append(f"voice of {who}")
        prompt = build_clip_prompt(
            self.scenes[index], self.style, total=len(self.scenes), pictures=roles,
            continues=continues, opens_on_picture=first_frame is not None and not continues)
        return (ClipRequest(prompt, self.lengths[index], self.aspect, first_frame=first_frame,
                            images=tuple(images), voices=tuple(samples)),
                ", ".join(how) or "text only")

    async def _render(self, index: int) -> None:
        request, how = await self._request(index)
        try:
            clip, _ = await create_clip_with_failover(request, unusable=self.unusable)
        except ClipRefused as exc:
            if not exc.about_input:
                self.refused_words += 1
                raise
            # Which picture it was is only certain when the agent supplied one: ours come
            # from clips the model itself has just made.
            supplied = bool(self.cast or self.own[index])
            if supplied and self.ask:
                self.refused_pictures[index] = str(exc)
                return
            logger.info("Clip %d refused its references (%s); trying with fewer", index + 1, exc)
            if self.own[index]:
                request, how = await self._request(index, own=False)
            else:
                request, how = await self._request(index, derived=False)
            clip, _ = await create_clip_with_failover(request, unusable=self.unusable)
            self.notes.append(f"clip {index + 1}: the model refused a reference ({exc}), so it "
                              f"was made without it. Check it before publishing.")
        clip, how = await self._listen(index, clip, how)
        self.clips[index], self.how[index] = clip, how

    async def _listen(self, index: int, clip: bytes, how: str) -> tuple[bytes, str]:
        """Make a clip once more when it says words nobody wrote. Once, because it is paid for.

        The second one goes out WITHOUT the voice samples: in every clip where the model
        babbled so far it had been given one, and right words in a slightly different voice
        beat the right voice talking nonsense.
        """
        scene = self.scenes[index]
        wrong = await asyncio.to_thread(hearing.problem_with, scene, clip)
        if not wrong:
            return await asyncio.to_thread(hearing.hush, scene, clip), how
        if wrong == hearing.UNCHECKED:           # a new one could not be checked either
            self.bad_speech[index] = wrong
            return clip, how
        logger.warning("Clip %d/%d: %s. Making it once more", index + 1, len(self.scenes), wrong)
        try:
            request, new_how = await self._request(index, voices=False)
            again, _ = await create_clip_with_failover(request, unusable=self.unusable)
        except Exception as exc:  # noqa: BLE001 - the first one exists, a gap would be worse
            logger.warning("The second try of clip %d failed: %s", index + 1, exc)
            self.bad_speech[index] = wrong
            return clip, how
        still = await asyncio.to_thread(hearing.problem_with, scene, again)
        muted = ""
        if still:
            logger.warning("Clip %d/%d again: %s", index + 1, len(self.scenes), still)
            again = await asyncio.to_thread(hearing.hush, scene, again)
            still = await asyncio.to_thread(hearing.problem_with, scene, again)
            muted = "" if still else ", muted while somebody talked"
        if still:
            self.bad_speech[index] = still
        return again, f"{new_how}, second try after wrong words{muted}"

    async def _make(self, index: int) -> None:
        try:
            needs = {0} if index else set()
            if self.continues[index]:
                needs.add(index - 1)
            needs.update(source for _, source in self._voices_for(index))
            for other in sorted(needs - {index}):
                await self.done[other].wait()
            if self.clips[index] is not None:
                return                            # handed back from an earlier call
            async with self.slots:
                if len(self.failed) >= _MAX_CLIP_FAILURES:
                    self.failed[index] = "not tried: the clips before it all failed"
                    return
                await self._render(index)
                if self.clips[index] is not None:
                    logger.info("Clip %d/%d done (%s, %d bytes)", index + 1, len(self.scenes),
                                self.how[index], len(self.clips[index]))
        except Exception as exc:  # noqa: BLE001 - one bad clip is a gap, not the end
            logger.error("Clip %d/%d failed, going on with the rest: %s", index + 1,
                         len(self.scenes), exc)
            self.failed[index] = str(exc)
        finally:
            self.done[index].set()

    async def run(self) -> None:
        await asyncio.gather(*(self._make(i) for i in range(len(self.scenes))))


def _keep(clips: list[bytes | None], reused: list[str]) -> list[str]:
    """Save every finished clip so a second call pays only for the missing ones."""
    out = []
    for clip, already in zip(clips, reused):
        path = already if clip is not None else ""
        if clip is not None and not path:
            try:
                path = save_bytes(clip, "mp4")
            except Exception as exc:  # noqa: BLE001 - losing one is not fatal
                logger.warning("Could not keep a finished clip: %s", exc)
        out.append(path)
    return out


async def perform_create_sequence(
    state: dict, scenes: list[str], *, style: str = "", seconds_each: int = 12,
    orientation: str = "portrait", scene_seconds: list[int] | None = None,
    scene_continuity: list[str] | None = None, cast_asset_paths: list[str] | None = None,
    reference_asset_paths: list[str] | None = None, reference_use: str = "look",
    rendered_asset_paths: list[str] | None = None, on_reference_refused: str = "ask",
) -> dict:
    """Render every scene, then merge them into one MP4."""
    scenes = [tag_lines(s) for s in (scenes or []) if (s or "").strip()]
    if not scenes:
        return {"error": "no_scenes", "message": "Pass at least one scene description."}
    stray = [s for s in scenes if _NOT_A_SCENE.match(s)]
    if stray:
        return {"error": "arguments_in_scenes",
                "message": f"These entries of `scenes` are not scenes: {stray}. Each one would be "
                           f"a clip. Pass them as their own arguments. Nothing was rendered."}
    if len(scenes) > MAX_CLIPS:
        return {"error": "too_many_scenes",
                "message": f"{len(scenes)} scenes, the most is {MAX_CLIPS} clips. Put several "
                           f"shots in one clip with [Shot 2] At 00:05.000 markers."}
    if not video.ffmpeg_available():
        return {"error": "ffmpeg_missing",
                "message": "Video merging needs imageio-ffmpeg (pip install -r requirements.txt)."}

    count = len(scenes)
    aspect = video_config.aspect_ratio(orientation)
    lengths = [video_config.clamp_seconds(s or seconds_each)
               for s in _per_clip(scene_seconds, count, 0)]
    late = [f"clip {i + 1} ({lengths[i]}s): {cut}" for i, scene in enumerate(scenes)
            for cut in late_cuts(scene, lengths[i])]
    if late:
        return {"error": "cut_past_the_end",
                "message": f"These cuts come after their clip has ended: {'; '.join(late)}. "
                           f"Times count from the start of EACH clip. Nothing was rendered."}
    unsayable = [f"clip {i + 1}: {why}" for i, scene in enumerate(scenes)
                 if (why := speech_problem(scene, lengths[i]))]
    if unsayable:
        return {"error": "speech_does_not_fit",
                "message": f"{'; '.join(unsayable)}. Nothing was rendered. Fix the scenes and "
                           f"call again."}
    continues = [i > 0 and (mode or "").strip().lower().startswith("cont")
                 for i, mode in enumerate(_per_clip(scene_continuity, count))]

    picture_notes: list[str] = []

    async def picture(path: str) -> bytes | None:
        data, note = await asyncio.to_thread(load_picture, path)
        if note:
            logger.warning("Reference %s unusable: %s", path, note)
            picture_notes.append(note)
        return data

    cast_paths = [p for p in (cast_asset_paths or []) if (p or "").strip()]
    if len(cast_paths) > MAX_CAST:
        picture_notes.append(f"only the first {MAX_CAST} cast pictures were used")
    cast = [data for p in cast_paths[:MAX_CAST] if (data := await picture(p)) is not None]
    own_paths = _per_clip(reference_asset_paths, count)
    own = [await picture(p) for p in own_paths]
    opens: list[bytes | None] = [None] * count
    if (reference_use or "").strip().lower().startswith(("open", "first", "frame")):
        for i, data in enumerate(own):
            if data is not None and not continues[i]:
                opens[i] = await asyncio.to_thread(media.opening_frame, data, aspect)
                if opens[i] is None:
                    picture_notes.append(SHAPE_NOTE.format(path=own_paths[i]))

    film = _Sequence(scenes, style, lengths, aspect, continues, cast, own, opens,
                     (on_reference_refused or "ask").strip().lower())
    reused = _per_clip(rendered_asset_paths, count)
    for i, path in enumerate(reused):
        if path in state.get("bad_speech", ()):
            reused[i] = path = ""                # known to say wrong words: make it again
        if path:
            try:
                film.clips[i] = await asyncio.to_thread(read_bytes, path)
                film.how[i] = "reused"
            except Exception as exc:  # noqa: BLE001 - render it again rather than fail
                logger.warning("Could not re-use clip %d (%s); rendering it again", i + 1, exc)
                reused[i] = ""
    await film.run()

    if film.refused_pictures:
        kept = await asyncio.to_thread(_keep, film.clips, reused)
        refused = [{"clip": i + 1, "asset_path": own_paths[i] or ", ".join(cast_paths),
                    "reason": why} for i, why in sorted(film.refused_pictures.items())]
        return {
            "error": "reference_refused", "refused": refused, "rendered_asset_paths": kept,
            "message": (
                "The model refused a picture: "
                + "; ".join(f"clip {r['clip']} ({r['asset_path']}): {r['reason']}"
                            for r in refused)
                + ". Nothing is broken, and the other clips are kept. Call this tool AGAIN with "
                  "the same scenes, `rendered_asset_paths` exactly as returned here, and a "
                  "DIFFERENT picture for the refused clip (or \"\" for none: it still gets the "
                  "cast pictures and stills of clip 1)."),
        }

    done = [i for i, clip in enumerate(film.clips) if clip is not None]
    if not done:
        # The whole first error: when the pool is the problem, the diagnosis (which
        # resource answered what) is the only thing in here anyone can act on.
        refused = film.refused_words == len(film.failed)
        return {"error": "video_refused" if refused else "video_generation_failed",
                "message": f"Every clip failed.\n{film.failed.get(0) or 'no reason given'}"}

    clips = [film.clips[i] for i in done]
    size = await asyncio.to_thread(video.frame_size, clips[0]) or (
        "768x1344" if aspect == "9:16" else "1344x768" if aspect == "16:9" else "768x768")
    try:
        merged = await asyncio.to_thread(video.concat_clips, clips, size)
        seconds = [round(await asyncio.to_thread(video.duration_seconds, c), 1) for c in clips]
        duration = round(await asyncio.to_thread(video.duration_seconds, merged), 1)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Merging failed")
        return {"error": "merge_failed", "message": str(exc),
                "rendered_asset_paths": await asyncio.to_thread(_keep, film.clips, reused)}

    path = save_bytes(merged, "mp4")
    details = [{"clip": i + 1, "seconds": s, "how": film.how[i]} for i, s in zip(done, seconds)]
    asset = {"path": path, "kind": "video", "public_url": public_url(path),
             "size": size, "seconds": duration, "clips": details}
    state.setdefault("assets", []).append(asset)
    result = {"asset_path": path, "public_url": asset["public_url"], "kind": "video",
              "size": size, "duration_seconds": duration, "clips_merged": len(clips),
              "clips": details}
    if picture_notes or film.notes:
        result["reference_notes"] = picture_notes + film.notes
    if film.bad_speech:
        state.setdefault("bad_speech", set()).add(path)
        result["wrong_words"] = [{"clip": i + 1, "problem": why}
                                 for i, why in sorted(film.bad_speech.items())]
        result["rendered_asset_paths"] = [
            "" if i in film.bad_speech else path for i, path in
            enumerate(await asyncio.to_thread(_keep, film.clips, reused))]
        result["speech_warning"] = (
            "Somebody listened to these clips and they do not say what you wrote, even after a "
            "second try. Do NOT publish this video as it is. Write a shorter, simpler line for "
            "each of them (one sentence, no lists, a clip just long enough for it) and call "
            "again with `rendered_asset_paths` as returned here: only those clips are paid for.")
    if film.failed:
        result["failed_clips"] = [{"clip": i + 1, "error": why[:400]}
                                  for i, why in sorted(film.failed.items())]
        result.setdefault("rendered_asset_paths",
                          await asyncio.to_thread(_keep, film.clips, reused))
        result["warning"] = (
            f"only {len(clips)} of {count} clips rendered, so this video has a gap. Rewrite the "
            f"failed scene if the model refused its wording, then call again with "
            f"`rendered_asset_paths` as returned here: only the missing clips are paid for.")
    return result


def _make_plan_video(state: dict):
    @function_tool
    async def plan_video(target_seconds: int, prefer_clip_seconds: int = 15) -> dict:
        """Split a video length into clips. Call it when the brief names a duration.

        One clip is 2 to 15 seconds, so 40 seconds is three clips. Fewer, longer clips are
        better: cuts INSIDE a clip are free and keep the cast identical, while every new
        clip is a seam. Every length can be hit exactly.

        Args:
            target_seconds: How long the finished video should be.
            prefer_clip_seconds: The longest a clip may be. Leave it at 15 unless the brief
                wants short separate clips.

        Returns ``scene_seconds`` to pass to ``create_video_sequence``. If there is
        dialogue, check the lengths against the words with ``plan_shot_timing``.
        """
        return plan_segments(target_seconds, prefer_clip_seconds, MAX_CLIPS)

    return plan_video


def _make_plan_shot_timing(state: dict):
    @function_tool
    async def plan_shot_timing(dialogue: list[str], action: list[str] | None = None,
                               scene_seconds: list[int] | None = None) -> dict:
        """How long each clip must be for the words in it. Call it whenever anyone speaks.

        Args:
            dialogue: One entry per clip: ALL the words spoken in that clip, exactly as
                written ("" if nobody speaks).
            action: Optional, one per clip: what happens on screen.
            scene_seconds: Optional: lengths you already chose, to check them. Leave it out
                to get the length each clip needs.

        Each clip comes back with ``seconds`` and ``fills``: "ok"; "over" (the last words
        will be cut off: use the length in ``note`` or move words to the next clip); "under"
        (nothing to fill the time: shorten it or add action). Pass ``scene_seconds`` on to
        ``create_video_sequence``.
        """
        return plan_clip_lengths(dialogue, action, scene_seconds)

    return plan_shot_timing


def _make_create_sequence(state: dict):
    if not video_config.enabled():
        return None

    @function_tool
    async def create_video_sequence(
        scenes: list[str],
        style: str = "",
        scene_seconds: list[int] | None = None,
        orientation: str = "portrait",
        cast_asset_paths: list[str] | None = None,
        reference_asset_paths: list[str] | None = None,
        reference_use: str = "look",
        scene_continuity: list[str] | None = None,
        rendered_asset_paths: list[str] | None = None,
        on_reference_refused: str = "ask",
        wordless: bool = False,
    ) -> dict:
        """Make several clips that belong together and merge them into one video with sound.

        Use it for any video longer than 15 seconds. The clips render in parallel and take
        about a minute. The tool keeps the film together by itself: every later clip is shown
        stills of clip 1, and a speaker keeps their voice. Your job is the directing.

        Args:
            scenes: One description per CLIP, in order (max 12). Write each in full: who is
                in frame, where, the time of day and light (repeat it in every scene), what
                happens in order, what the camera does. In ENGLISH, whatever language the
                video is in: only the words inside <d> tags are in the audience's language.
                - Several shots in one clip: ``[Shot 2] At 00:05.000, the camera cuts to a
                  close-up of ...``. Times count from the start of THAT clip. Each cut must
                  show something new. Without a marker the clip is one continuous shot.
                - End with ``Sound: ...``: what is heard in the place, things only, no voices.
                  ``Music: ...`` after it, only if the brief wants music.
                - Speech: ``The boy with a bright, childlike voice (S1) says: <d>[Persian]
                  the exact words</d>``. Keep one ID per character through the WHOLE video:
                  that is what keeps the voice the same. Write each line ONCE, in the shot
                  where it starts; it runs on over the cuts. A narrator "says in an off-screen
                  voiceover" and has an ID too.
                - Clip 1 sets the look of all the others, so show the main characters clearly
                  in it.
            style: What stays the same in every clip: art style, palette, lens and mood, and
                each recurring character (age, hair, build, clothes, marks). Sent with every
                clip word for word. No spoken lines here.
            scene_seconds: The length of each clip, any whole number from 2 to 15 (12 when
                left out). Use ``plan_video`` or ``plan_shot_timing``.
            orientation: "portrait" (Reels/TikTok/Shorts), "landscape" (YouTube/X), "square".
            cast_asset_paths: Up to 4 pictures of the recurring characters, attached to EVERY
                clip: reference attachments, saved photos, or a character sheet from
                ``generate_image`` for a DRAWN cast. Optional: stills of clip 1 already go with
                every later clip, so do not generate a sheet of realistic people for this.
            reference_asset_paths: One picture per clip, same order as ``scenes`` ("" for
                none), for example the comic panel this clip tells.
            reference_use: How those per-clip pictures are used. "look" (default): stage the
                scene freely with that picture's characters and style. "opening": the clip
                STARTS on that exact picture; it must have the clip's shape.
            scene_continuity: Per clip: "" (default) is a new shot; "continue" starts the clip
                on the last frame of the clip before it, for an action that runs on across
                the seam. Use it only where the action really continues.
            rendered_asset_paths: Clips already made, one per scene, "" where there is none.
                Pass back what an earlier result gave you, so only missing clips are paid for.
            on_reference_refused: "ask" (default) returns ``error="reference_refused"`` when
                the model rejects one of your pictures, with every other clip kept, so you can
                choose another. "fallback" makes that clip without the picture.
            wordless: Leave False. A video has spoken words, and one with none anywhere is
                refused before anything is rendered. Set True ONLY when the brief, the
                operator note or the Video style asks for a word-less video; it is recorded on
                the run. A brief allowing "at most one phrase" is not word-less: use the
                phrase. What an earlier video did is not a reason.

        Returns the merged ``asset_path``, its real ``duration_seconds`` (caption that one)
        and, per clip, ``how`` it was anchored. Read ``warning``, ``failed_clips``,
        ``speech_warning`` and ``reference_notes`` before publishing. Every clip with a line is
        listened to and compared with your words; ``wrong_words`` names those that say
        something else.
        """
        if state.get("video_failures", 0) >= 2:
            return {"error": "video_circuit_open",
                    "message": "Video generation failed repeatedly this run."}
        style, style_source, style_note = resolve_style(state, style)
        refused = speech_check(state, scenes, wordless)
        if refused:
            return refused     # before any render; not a video failure either
        result = await perform_create_sequence(
            state, scenes, style=style, orientation=orientation, scene_seconds=scene_seconds,
            scene_continuity=scene_continuity, cast_asset_paths=cast_asset_paths,
            reference_asset_paths=reference_asset_paths, reference_use=reference_use,
            rendered_asset_paths=rendered_asset_paths,
            on_reference_refused=on_reference_refused)
        # Only a broken service counts toward the circuit breaker. A refused picture or a
        # cut past the end is a QUESTION: the agent answers it and calls straight back.
        if result.get("error") in {"video_generation_failed", "merge_failed"}:
            state["video_failures"] = state.get("video_failures", 0) + 1
        result["style_source"] = style_source
        if style_note:
            result["style_note"] = style_note
        if result.get("asset_path"):
            record_used_style(state, style)
        return result

    return create_video_sequence


register_tool("plan_video", _make_plan_video)
register_tool("plan_shot_timing", _make_plan_shot_timing)
register_tool("create_video_sequence", _make_create_sequence)

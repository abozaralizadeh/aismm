"""How one clip's prompt is put together, and how long its words take to say.

The rules here were measured on Fal MiniMax H3 Max (2026-12-31), not copied from Sora:

* **One clip can hold several shots.** ``[Shot 2] At 00:05.000, the camera cuts to ...``
  cut on that exact frame in every test. So a clip boundary is no longer the only place a
  cut can be, and a 15-second clip with three shots needs no consistency tricks at all:
  the cast cannot drift inside one render.
* **Without a cut marker the model may still cut** when a scene lists several moves. A
  scene with no marker therefore gets "One continuous shot, no cuts." A cut the agent
  wrote without its marker is given one (``mark_cuts``), so that rule never forbids it.
* **Lines go in ``<d>[Language] ...</d>``** after a speaker with a stable ID, ``(S1)``.
  They come out word for word, in the right mouth, in Persian and Italian too. Plain
  double quotes are the model's notation for text ON SCREEN, so quoted speech is turned
  into a tagged line before it is sent.
* **Spare room after a line gets filled with invented speech** ("Went red-east in the
  bloat words"). Saying that nobody speaks after the written lines stopped it in every
  re-test. This is about WORDS only: what the clip sounds like otherwise (music, effects)
  is the brief's decision, so nothing here adds music or rules it out.
* **Pictures are named by number and given a job.** "Image 1 is a still from an earlier
  clip: keep the character, not the framing or the place" kept a character identical in a
  new place at another time of day.
"""
from __future__ import annotations

import math
import re

from . import video_config

_TAG = re.compile(r"<d>(.*?)</d>", re.I | re.S)
_SPEAKER = re.compile(r"\((S\d{1,2})\)")
# "always S1", without the brackets that make it an ID. Never inside a line.
_BARE_SPEAKER = re.compile(r"(?<![\w(])(S\d{1,2})(?![\w)])")
_CUT = re.compile(r"\[\s*shot\s*\d+\s*\]", re.I)
_CUT_AT = re.compile(r"\[\s*shot\s*(\d+)\s*\]\s*at\s*(\d{1,2}):(\d{1,2}(?:\.\d+)?)", re.I)
# The same cut written without its marker ("At 00:06.000, cut to ..."), as the agent often does.
_BARE_CUT_AT = re.compile(r"\bat\s+(\d{1,2}:\d{1,2}(?:\.\d+)?)\s*,?\s*(?:(?:the\s+)?camera\s+|we\s+)?"
                          r"cuts?\s+to\b|\bcuts?\s+at\s+(\d{1,2}:\d{1,2}(?:\.\d+)?)\s*,?\s+to\b", re.I)
# Also without a time, and in the other languages scenes get written in: an Italian reel
# asked for a "stacco" in every clip, was told "no cuts" beside it, and the camera slid off
# her face and back instead.
_ASKS_FOR_CUT = re.compile(r"\bcuts?\s+(?:back\s+)?to\b|\bstacc(?:o|hi|a)\b|\btaglio\s+su\b|"
                           r"\bcoupe\s+(?:sur|vers|à)\b|\bcorte\s+(?:a|para)\b|"
                           r"\b(?:schnitt|umschnitt)\s+auf\b|\bکات\b", re.I)
_QUOTED_LINE = re.compile(r"[\"“”«„]([^\"“”«»„\n]{2,})[\"“”»]")
# Quoted words that belong to an OBJECT in the picture are not a line.
_WRITTEN = re.compile(r"(?i)\b(sign|label|poster|page|screen|title[ds]?|written|reads?|reading|"
                      r"word|words|text|letters?|called|named)\W*$")

NO_TEXT = "No on-screen text, captions, subtitles, logos or watermarks."
ONE_SHOT = "One continuous shot, no cuts."
ONLY_THESE_WORDS = (
    "The only words spoken are the ones inside the <d> tags, once each, by the speaker named "
    "there. After them nobody speaks: no extra words, no murmuring.")
NOBODY_SPEAKS = ("Nobody speaks in this clip: no voices, no murmuring, and nobody moves their lips "
                 "as if talking.")
CAST_CONTRACT = (
    "The characters never change: same design, face, proportions, clothes, colours and art "
    "style in every clip of this video. The place, the time of day, the light and the "
    "framing follow the scene below.")


def tag_lines(scene: str) -> str:
    """Turn quoted speech into the model's ``<d>`` form, unless the scene already uses it.

    Speaker IDs get their brackets here too: without them nobody was recognised as the
    narrator, and every clip would have come back with a voice of its own.
    """
    if _TAG.search(scene or ""):
        parts = re.split(r"(<d>.*?</d>)", scene, flags=re.I | re.S)
        return "".join(p if i % 2 else _BARE_SPEAKER.sub(r"(\1)", p)
                       for i, p in enumerate(parts))

    def swap(match: re.Match) -> str:
        if _WRITTEN.search(scene[max(match.start() - 30, 0):match.start()]):
            return match.group(0)
        return f"<d>{match.group(1).strip()}</d>"

    return _QUOTED_LINE.sub(swap, scene or "")


def speakers(scene: str) -> list[str]:
    """The IDs that have a line in this scene, in order: ``["S1", "S2"]``."""
    out: list[str] = []
    for line in _TAG.finditer(scene or ""):
        before = _SPEAKER.findall(scene[:line.start()])
        if before and before[-1] not in out:
            out.append(before[-1])
    return out


def mark_cuts(scene: str) -> str:
    """Give timed cuts their ``[Shot n]`` marker when the scene has none.

    Without it a scene asking for a cut was sent beside "One continuous shot, no cuts".
    """
    if _CUT.search(scene or ""):
        return scene
    count = 1

    def mark(match: re.Match) -> str:
        nonlocal count
        count += 1
        return f"[Shot {count}] At {match.group(1) or match.group(2)}, the camera cuts to"

    return _BARE_CUT_AT.sub(mark, scene or "")


def late_cuts(scene: str, seconds: float) -> list[str]:
    """Cuts placed at or past the end of the clip, which would simply never happen."""
    return [f"[Shot {number}] at {minutes}:{rest}"
            for number, minutes, rest in _CUT_AT.findall(mark_cuts(scene))
            if int(minutes) * 60 + float(rest) >= seconds]


# Faster than anybody in the test clips spoke, so only a line that cannot fit is refused.
_FASTEST_WORDS_PER_SECOND = 3.0


# Somebody talking. The model gives them words whether or not any were written: "The
# audiologist explains with a gentle hand gesture", beside "No dialogue" and "Nobody speaks
# in this clip", came back talking in no language at all (a live reel, 2026-12-31).
_TALKING = re.compile(
    r"\b(?:explain(?:s|ing)?|talk(?:s|ing)?|speak(?:s|ing)?|chat(?:s|ting)?|narrat(?:es?|or|ing|ion)|"
    r"discuss(?:es|ing)?|convers(?:es?|ing|ations?)|whisper(?:s|ing)?|voice-?overs?|"
    r"phone calls?|on the phone|answers? (?:the|a|her|his|their) (?:phone|call))\b", re.I)
# "nobody speaks", "without talking": the same words, saying the opposite.
_NOT_TALKING = re.compile(r"\b(?:no|not|never|without|nobody|none|neither|nor|\w+n[’']t)\b[^.;,:\n]*", re.I)


def talking_without_words(scene: str) -> str:
    """The word that has somebody talking in a scene with no line, or ""."""
    if _TAG.search(tag_lines(scene)):
        return ""
    found = _TALKING.search(_NOT_TALKING.sub(" ", scene or ""))
    return found.group(0) if found else ""


def speech_problem(scene: str, seconds: float) -> str:
    """Why this clip's lines can not be said in it, or "". Asked BEFORE anything is paid for.

    The case that made this: a voiceover written out again in full in each shot of the clip,
    so the narrator had to say it three times in twelve seconds.
    """
    talking = talking_without_words(scene)
    if talking:
        return (f"\"{talking}\" has somebody talking, but no words are written, and the model would "
                f"invent them in no real language. Write the exact words in <d> tags, or show "
                f"something done in silence: a look, a hand on a shoulder, someone listening to a "
                f"sound")
    lines = [" ".join(re.sub(r"\[[^\]]*\]", " ", line).split()).lower()
             for line in _TAG.findall(tag_lines(scene))]
    long = [line for line in lines if len(line.split()) > 3]     # "No, no!" may come back
    if len(set(long)) < len(long):
        return ("the same line is written more than once, and it would be said every time. Write "
                "it ONCE, in the shot where it starts: a voice runs on over the cuts by itself")
    words = sum(len(line.split()) for line in lines)
    if words / _FASTEST_WORDS_PER_SECOND > seconds:
        return f"{words} words do not fit in {seconds:g} seconds; about two a second do"
    return ""


def build_clip_prompt(scene: str, style: str = "", *, total: int = 1,
                      pictures: list[str] | None = None, continues: bool = False,
                      opens_on_picture: bool = False) -> str:
    """Style, what each picture is for, the rules, then the scene as written.

    ``pictures`` are the job descriptions of "Image 1", "Image 2", ... and "Audio 1", in
    the order they are attached. The scene goes LAST and in its own words, because the agent may
    end it with the model's own sound and music paragraphs, and a rule placed after those
    would read as part of the music.
    """
    scene = mark_cuts(tag_lines(scene.strip()))
    style = tag_lines(style.strip())
    parts = []
    if style:
        parts.append(f"STYLE: {style}")
    if pictures:
        parts.append("REFERENCES: " + " ".join(pictures))
    if total > 1 and (style or pictures):
        parts.append(CAST_CONTRACT)
    if continues:
        parts.append("The first frame given is the LAST frame of the previous clip. Carry on from "
                     "it: this is the next moment, so do not restart or repeat the action.")
    elif opens_on_picture:
        parts.append("The clip opens on the first frame given. Animate it as the scene says.")
    cuts = _CUT.search(scene) or _ASKS_FOR_CUT.search(_TAG.sub("", scene))
    rules = [] if cuts else [ONE_SHOT]
    if _TAG.search(scene):
        rules.append(ONLY_THESE_WORDS)
    else:                   # whoever the style mentions: with no words written, nobody talks
        rules.append(NOBODY_SPEAKS)
    parts.append(" ".join([*rules, NO_TEXT]))
    parts.append(f"SCENE: {scene}")
    return "\n".join(parts)


# --- length ------------------------------------------------------------------------ #

# Words per second, on the slow side of what the test clips did (2.0 to 3.0).
_WORDS_PER_SECOND = 2.3
_LEAD_IN_SECONDS = 0.7         # nobody starts talking on frame 1 ...
_TAIL_SECONDS = 1.0            # ... or stops on the last one
# How much of a clip its lines may take. Above it the last words get cut off when the
# delivery runs slow; the gap is the margin.
_FILL_CEILING = 0.85
_FILL_FLOOR = 0.4
_SILENT_SECONDS = 6            # a clip with no line and no length asked for


def estimate_speech_seconds(text: str) -> float:
    """Roughly how long it takes to SAY ``text``, with lead-in and tail."""
    words = len(re.sub(r"</?d>|\[[^\]]*\]", " ", text or "").split())
    if not words:
        return 0.0
    return _LEAD_IN_SECONDS + words / _WORDS_PER_SECOND + _TAIL_SECONDS


def plan_clip_lengths(dialogue: list[str], action: list[str] | None = None,
                      seconds: list[int] | None = None) -> dict:
    """The length each clip needs for its words, or a check of the lengths given.

    Clips can be any length now, so timing is no longer about squeezing a story into a
    fixed clip: the words set the length. What is left to catch is a clip whose words do
    not fit even the longest one, a length somebody chose that cuts a line off, and a
    clip with nothing happening in it.
    """
    dialogue, action, seconds = list(dialogue or []), list(action or []), list(seconds or [])
    count = max(len(dialogue), len(action), len(seconds))
    rows, notes = [], []
    for index in range(count):
        words = str(dialogue[index] or "") if index < len(dialogue) else ""
        acting = str(action[index] or "") if index < len(action) else ""
        asked = seconds[index] if index < len(seconds) else 0
        speech = estimate_speech_seconds(words)
        needed = math.ceil(speech / _FILL_CEILING) if speech else _SILENT_SECONDS
        length = video_config.clamp_seconds(asked or needed)
        verdict = "ok"
        if speech > length * _FILL_CEILING:
            verdict = "over"
            fix = (f"give it {needed}s" if needed <= video_config.MAX_SECONDS else
                   "split the line over two clips")
            notes.append(f"clip {index + 1}: about {speech:.1f}s of speech in {length}s, the end "
                         f"will be cut off; {fix}")
        elif asked and speech < length * _FILL_FLOOR and not acting.strip():
            verdict = "under"
            notes.append(f"clip {index + 1}: only about {speech:.1f}s of its {length}s is spoken "
                         f"and no action was given; shorten it or give it something to show")
        row = {"clip": index + 1, "seconds": length, "fills": verdict}
        if speech:
            row["speech_seconds"] = round(speech, 1)
        rows.append(row)
    lengths = [row["seconds"] for row in rows]
    return {"clips": rows, "scene_seconds": lengths, "total_seconds": sum(lengths),
            "note": " · ".join(notes) or ("" if rows else "pass one entry per clip")}


def plan_segments(target_seconds: int, prefer: int = 15, max_clips: int = 12) -> dict:
    """Split a target duration into the fewest clips of about equal length."""
    target = int(target_seconds or 0)
    if target <= 0:
        return {"scene_seconds": [], "total_seconds": 0, "clip_count": 0,
                "note": "target_seconds must be positive"}
    longest = video_config.clamp_seconds(prefer, default=video_config.MAX_SECONDS)
    count = math.ceil(target / longest)
    note = ""
    if count > max_clips:
        count, longest = max_clips, video_config.MAX_SECONDS
        if target > count * longest:
            target = count * longest
            note = f"{target}s is the longest video one call can make"
    target = max(target, count * video_config.MIN_SECONDS)
    short, extra = divmod(target, count)
    lengths = [short + 1] * extra + [short] * (count - extra)
    return {"scene_seconds": lengths, "total_seconds": sum(lengths), "clip_count": count,
            "note": note}

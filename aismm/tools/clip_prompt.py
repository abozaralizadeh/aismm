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
* **The prompt has the model's OWN fields**, from MiniMax's prompt guide (their repository,
  ``h3-prompt-writing``): ``integrated_multimodal_description`` / ``overall_soundscape`` /
  ``non_diegetic_music``, or the six-section form when pictures or voices are attached. We
  used to send a paragraph of rules of our own. MiniMax calls the rewriting into this form
  "critical to the quality", and we have the provider's rewriter switched off.
* **``<d>`` is a special TOKEN that starts speech, never a word to write about.** Our rules
  said "the ones inside the <d> tags", so every clip with a line opened speech twice and
  closed it once, and two live reels had invented words in them (2026-12-31). ``check_tokens``
  makes that impossible.
* **Silence is described, not forbidden**: closed lips after the last word (their guide's own
  wording) and always a soundscape, because an empty one gets filled with mumbling. This is
  about WORDS only: music is the brief's decision, so nothing here adds it or rules it out.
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
LIPS_CLOSED = "Everyone's lips remain completely closed from the first frame to the last."
AFTER_THE_LINE = ("After these words everyone's lips close and stay closed, and only the sounds of "
                  "the place remain.")
AFTER_A_VOICEOVER = "while the lips of everyone on screen remain completely closed."
PLAIN_SOUND = ("The natural sounds of this place and of the actions shown, steady from the first "
               "second to the last.")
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
    r"sings?|singing|choir|shout(?:s|ing)?|phone calls?|on the phone|answers? (?:the|a|her|his|their) (?:phone|call))\b", re.I)
# "nobody speaks", "without talking": the same words, saying the opposite.
_NOT_TALKING = re.compile(r"\b(?:no|not|never|without|nobody|none|neither|nor|\w+n[’']t)\b[^.;,:\n]*", re.I)


_BIRDS = re.compile(r"\bbirds?\W+(?:\w+\W+){0,2}?(?:sing\w*|chorus)|\bsinging birds?\b", re.I)
# Voices as a background sound come out as made-up speech in front.
_BACKGROUND_VOICES = re.compile(r"\b(?:voices?|chatter|announcements?|loudspeakers?|television|tv|"
                                r"radio)\b", re.I)

# "Sound: ...", "Heard: ..." and "Music: ..." paragraphs, wherever the agent put them.
_LABEL = re.compile(
    r"(?:^|(?<=[.!?>])\s+|\n)\s*(?:(?P<sound>overall_soundscape|soundscape|ambient sounds?|sounds? heard|"
    r"sound effects|sounds?|heard|hear|audio)|(?P<music>non_diegetic_music|background music|music|"
    r"score|soundtrack))\s*:\s*", re.I)


def split_sound(scene: str) -> tuple[str, str, str]:
    """``(what is seen and said, what is heard, the music)``; "" for what is not there."""
    body, heard, music, at = [], [], [], 0
    for label in _LABEL.finditer(scene or ""):
        if label.start() < at:
            continue
        rest = scene[label.end():]
        stop = min((m.start() for m in (_LABEL.search(rest), _CUT.search(rest)) if m),
                   default=len(rest))
        if _TAG.search(rest[:stop]) or not rest[:stop].strip():
            continue                             # a line in it: that is not a sound
        body.append(scene[at:label.start()])
        (heard if label.group("sound") else music).append(rest[:stop].strip())
        at = label.end() + stop
    body.append(scene[at:])
    return (" ".join(b.strip() for b in body if b.strip()), " ".join(heard), " ".join(music))


def close_mouths(body: str) -> str:
    """Say what the mouths do when nobody talks, the way the model's guide does it."""
    lines = list(_TAG.finditer(body))
    if not lines:
        return f"{body} {LIPS_CLOSED}"
    out, at = [], 0
    for i, line in enumerate(lines):
        before, after = body[at:line.start()], body[line.end():]
        out += [before, line.group(0)]
        at = line.end() + len(after) - len(after.lstrip(" .,;"))
        told = "lips" in after[:90].lower()
        if re.search(r"(?i)voice-?over|off-?screen|narrat", before) and not told:
            out.append(f" {AFTER_A_VOICEOVER}")
        if i == len(lines) - 1:
            out.append(f" {AFTER_THE_LINE}")
        out.append(" ")
    return "".join(out + [body[at:]]).strip()


def check_tokens(prompt: str) -> str:
    """The prompt, with every speech token paired. A loose one makes the model talk."""
    parts = re.split(r"(<d>(?:(?!</?d>).)*</d>)", prompt, flags=re.I | re.S)
    return "".join(part if i % 2 else re.sub(r"(?i)</?d>", "", part)
                   for i, part in enumerate(parts))


def talking_without_words(scene: str) -> str:
    """The word that has somebody talking in a scene with no line, or ""."""
    if _TAG.search(tag_lines(scene)):
        return ""
    found = _TALKING.search(_BIRDS.sub(" ", _NOT_TALKING.sub(" ", scene or "")))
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
    ghosts = _BACKGROUND_VOICES.search(_NOT_TALKING.sub(" ", split_sound(scene)[1]))
    if ghosts:
        return (f"\"{ghosts.group(0)}\" in its sound would come out as made-up speech. Let the sound "
                f"be things: rain, steps, dishes, traffic, a hum")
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


# "Clip 2, 13 seconds." at the start is a note to us, not something to film (or to read out).
_CLIP_NUMBER = re.compile(r"^\s*(?:clip|scene)\s*\d+\s*[,.:]\s*(?:\d+\s*(?:s|seconds?)\s*[,.:]\s*)?", re.I)


def build_clip_prompt(scene: str, style: str = "", *, total: int = 1,
                      pictures: list[str] | None = None, continues: bool = False,
                      opens_on_picture: bool = False) -> str:
    """The scene in the fields the model was trained on.

    ``pictures`` are the job descriptions of "Image 1", "Image 2", ... and "Audio 1", in
    the order they are attached; with any of them the model expects its reference form.
    """
    scene = _CLIP_NUMBER.sub("", mark_cuts(tag_lines(scene.strip())))
    style = tag_lines(style.strip())
    body, sound, music = split_sound(scene)
    cuts = _CUT.search(body) or _ASKS_FOR_CUT.search(_TAG.sub("", body))
    body = re.sub(r"(?i)^\s*\[\s*shot\s*1\s*\]\s*", "", close_mouths(body))
    opening = [] if cuts else [ONE_SHOT]
    if continues:
        opening.append("It opens on the first frame given, the LAST frame of the previous clip, and "
                       "carries on from it: the next moment, so do not restart or repeat the action.")
    elif opens_on_picture:
        opening.append("It opens on the first frame given and brings it to life.")
    shot = " ".join(["[Shot 1]", *opening, NO_TEXT, body])
    contract = CAST_CONTRACT if total > 1 and (style or pictures) else ""

    if pictures:
        voices = any(p.startswith("Audio") for p in pictures)
        parts = [
            "subject_definitions:\n" + "\n".join(pictures),
            f"summary:\n[reference generation{' + audio reference' if voices else ''}] A new clip of "
            f"the same film, with the characters of the reference pictures in a new scene.",
            "retention_analysis:\n" + (contract or "The characters and the look are preserved; the "
                                       "action is new."),
            "detailed_description:\n" + (f"{style}\n" if style else "") + shot,
        ]
    else:
        parts = [f"integrated_multimodal_description: {' '.join(filter(None, [style, contract]))} "
                 f"{shot}".replace(":  ", ": ")]
        if opens_on_picture or continues:
            parts.insert(0, "For the target video, at 0.00 seconds into the target video, <Picture 1> "
                            "(from [Shot 1]) is fully referenced.")
    parts.append(f"overall_soundscape: {sound or PLAIN_SOUND}")
    if music:
        none = re.fullmatch(r"(?i)\W*(n/?a|none|no(?: background)? music)\W*", music)
        parts.append(f"non_diegetic_music: {'N/A' if none else music}")
    return check_tokens("\n\n".join(parts))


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

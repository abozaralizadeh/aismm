"""Listen to a finished clip and compare it with the lines it was meant to say.

Why: the video model fills pauses with invented speech. A live reel (2026-12-31) said its
Italian line, then "Mi raviavu tu com'a di l'uturrituna", then the rest of the line, and it
was published, because the agent cannot hear and nothing else listened. Asking the model
not to do it helps and does not settle it. This does: speech recognition on our own
machine, no API and no cost.

It runs in a SEPARATE process, one at a time: the recogniser needs about 1 GB, which must
go back to the machine afterwards, and a crash in it must not take the web server along.

A clip with NO line is listened to as well, by a voice detector: any talk in it is invented.
The first version skipped those, and the next live reel had two of them talking nonsense. As
nothing is meant to be said there, a second bad one is simply muted while they talk.

It judges only what it can judge. Small mishearings are normal ("nufar" for "nufār"), so
the question is never "is every word right" but "are there words nobody wrote" and "is a
good part of the line missing".

It fails CLOSED. A clip that could not be checked, or that still says something else after a
second render, is not published: the ``publish`` tool refuses its file. Before that,
``hush`` mutes the invented part when the written line is there in full.
"""
from __future__ import annotations

import difflib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("aismm.hearing")

MODEL = "small"
_TIMEOUT_SECONDS = 180
_ONE_AT_A_TIME = threading.Semaphore(1)

# Whisper needs codes, the scenes carry names. Unlisted means "work it out yourself".
_LANGUAGES = {
    "italian": "it", "italiano": "it", "english": "en", "persian": "fa", "farsi": "fa",
    "french": "fr", "spanish": "es", "german": "de", "portuguese": "pt", "arabic": "ar",
    "turkish": "tr", "dutch": "nl", "russian": "ru", "hindi": "hi", "polish": "pl",
}
_LINE = re.compile(r"<d>\s*(?:\[([^\]]*)\])?\s*(.*?)</d>", re.I | re.S)

# At least this many words nobody wrote, in one place, make a clip bad. Three is what
# mishearing never reached on the good test clips.
_EXTRA_WORDS = 3
_MISSING_SHARE = 0.4
# Seconds of talk that nobody wrote. On 18 real clips the good ones had 0.2 at most and the
# bad ones 1.4 or more.
_STRAY_SECONDS = 1.0
# Shorter talk than this in a clip with no line is not worth a second render: it is muted.
_BLIP_SECONDS = 0.3
# Scenes that ask for voices without words. Those are heard as talk, so they get more room.
_LAUGHTER_SECONDS = 2.5
UNCHECKED = "nobody could check what it says, because the speech recognition did not work"
_VOICES_WANTED = re.compile(r"(?i)\b(laugh\w*|giggl\w*|cheers?|cheering|chuckl\w*|coos|cooing|"
                            r"crying|sobs?|sobbing|screams?|humming|hums a)\b")
_RULED_OUT = re.compile(r"(?i)\b(no|not|never|without|nobody)\b[^.;,\n]*")


@dataclass
class Heard:
    """What is in a clip: the ``words`` that could be made out, the talk (``stray``, in
    ``(start, end)`` seconds) that no words were found for, and when each word is said
    (``timed``: ``(start, end, word)``)."""
    words: str = ""
    stray: list[tuple[float, float]] = field(default_factory=list)
    timed: list[tuple[float, float, str]] = field(default_factory=list)

    @property
    def stray_seconds(self) -> float:
        return sum(end - start for start, end in self.stray)


def enabled() -> bool:
    from .config import settings

    return settings.video_speech_check


def script_of(scene: str) -> tuple[str, str]:
    """``(all the words the scene says, language code or "")``."""
    found = _LINE.findall(scene or "")
    language = next((_LANGUAGES.get(name.strip().lower(), "") for name, _ in found if name), "")
    return " ".join(words.strip() for _, words in found), language


def _words(text: str) -> list[str]:
    """Bare lower-case words: no accents, vowel marks, punctuation or joiners."""
    text = unicodedata.normalize("NFKD", (text or "").replace("\u200c", " ").lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.findall(r"\w+", re.sub(r"['’]", " ", text))


def _differences(want: list[str], got: list[str]) -> tuple[list[tuple[int, int]], int]:
    """``(which of the heard words nobody wrote, how many written ones are missing)``."""
    extra, missing = [], 0
    for kind, a1, a2, b1, b2 in difflib.SequenceMatcher(None, want, got, False).get_opcodes():
        if kind == "equal":
            continue
        # Mishearing swaps words for similar-looking ones, so letters decide, not words:
        # "l'ho tenuto" against "lo tenuto" is the same line.
        meant, said = "".join(want[a1:a2]), "".join(got[b1:b2])
        if meant and difflib.SequenceMatcher(None, meant, said, False).ratio() >= 0.6:
            continue
        surplus = (b2 - b1) - (a2 - a1)
        if surplus >= _EXTRA_WORDS or (b2 - b1 >= 5 and meant):
            extra.append((b1, b2))
        missing += max(a2 - a1 - (b2 - b1), 0)
    return extra, missing


def compare(written: str, heard: str) -> dict:
    """What was said that nobody wrote (``extra``), and how much is missing (``missing``)."""
    want, got = _words(written), _words(heard)
    extra, missing = _differences(want, got)
    return {"extra": [" ".join(got[a:b]) for a, b in extra],
            "missing": missing / len(want) if want else 0.0}


def _listen(clip: bytes, language: str = "", words: bool = True) -> Heard | None:
    """``listen``, tried twice. None when it does not work."""
    for attempt in (1, 2):
        try:
            return listen(clip, language, words=words)
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not listen to a clip (try %d of 2): %s", attempt, exc)
    return None


def _stray_limit(scene: str) -> float:
    plain = _RULED_OUT.sub(" ", _LINE.sub(" ", scene or ""))
    return _LAUGHTER_SECONDS if _VOICES_WANTED.search(plain) else _STRAY_SECONDS


def problem_with(scene: str, clip: bytes) -> str:
    """What is wrong with the speech in ``clip``, in words, or "" when it is fine.

    ``UNCHECKED`` when the recogniser does not work: not knowing is not "fine".
    """
    if not enabled():
        return ""
    written, language = script_of(scene)
    heard = _listen(clip, language, words=bool(written))
    if heard is None:
        return UNCHECKED
    stray = heard.stray_seconds >= _stray_limit(scene)
    if not written:
        return (f"somebody talks for {heard.stray_seconds:.1f} seconds although the scene has no "
                f"line") if stray else ""
    if not heard.words:
        return ("somebody talks, but not one word of the line can be made out" if stray else
                "the line is not said at all")
    verdict = compare(written, heard.words)
    if verdict["extra"]:
        return f"it says words nobody wrote: \"{' ... '.join(verdict['extra'])}\""
    if verdict["missing"] >= _MISSING_SHARE:
        return f"part of the line is missing; it only says \"{heard.words}\""
    if stray:
        return f"for {heard.stray_seconds:.1f} seconds somebody says something that is no language"
    return ""


def hush(scene: str, clip: bytes) -> bytes:
    """The clip with everything muted that nobody wrote. Unchanged when there is nothing.

    For a clip with no line that is any talk. For one with a line it is the invented words
    around it, found by the time they are said. Silence for a moment is better than
    nonsense. The caller checks the result again, so a line that got hurt is noticed.
    """
    if not enabled():
        return clip
    written, language = script_of(scene)
    heard = _listen(clip, language, words=bool(written))
    if heard is None:
        return clip
    spans = [s for s in heard.stray if s[1] - s[0] >= _BLIP_SECONDS]
    if written:
        said = [(a, b, w) for a, b, text in heard.timed for w in _words(text)]
        extra, _ = _differences(_words(written), [w for _, _, w in said])
        spans += [(said[a][0], said[b - 1][1]) for a, b in extra]
    elif _stray_limit(scene) == _LAUGHTER_SECONDS and heard.stray_seconds < _LAUGHTER_SECONDS:
        return clip
    if not spans:
        return clip
    from . import video

    try:
        return video.mute(clip, spans)
    except Exception as exc:  # noqa: BLE001 - the caller checks the result again
        logger.warning("Could not mute the talk in a clip: %s", exc)
        return clip


def listen(clip: bytes, language: str = "", words: bool = True) -> Heard:
    """Who talks in a clip and what they say. ``words=False`` only finds the talking (fast)."""
    from . import video

    with tempfile.TemporaryDirectory() as folder:
        sound = os.path.join(folder, "sound.raw")
        source = os.path.join(folder, "clip.mp4")
        Path(source).write_bytes(clip)
        video.decode_sound(source, sound)
        with _ONE_AT_A_TIME:
            done = subprocess.run(
                [sys.executable, "-m", "aismm.hearing", sound, language or "-",
                 "words" if words else "talk"],
                capture_output=True, timeout=_TIMEOUT_SECONDS,
                env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
    if done.returncode:
        raise RuntimeError(done.stderr.decode("utf-8", "replace").strip()[-300:])
    out = json.loads(done.stdout.decode("utf-8").strip().splitlines()[-1])
    return Heard(out["words"], [tuple(s) for s in out["stray"]], [tuple(w) for w in out["timed"]])


def without_words(talk: list[tuple[float, float]], words: list[tuple[float, float]],
                  step: float = 0.05, slack: float = 0.3) -> list[tuple[float, float]]:
    """The parts of ``talk`` during which none of ``words`` is being said."""
    out: list[tuple[float, float]] = []
    for start, end in talk:
        opened = None
        for i in range(round((end - start) / step) + 1):
            at = start + i * step
            covered = any(a - slack <= at <= b + slack for a, b in words)
            if not covered and opened is None:
                opened = at
            if opened is not None and (covered or at >= end - step / 2):
                out.append((round(opened, 2), round(at, 2)))
                opened = None
    return out


def _worker(path: str, language: str, want_words: bool) -> dict:
    """Runs in the separate process: raw 16 kHz mono samples in, words and stray talk out."""
    import numpy
    from faster_whisper import WhisperModel
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    samples = numpy.fromfile(path, dtype="<i2").astype("float32") / 32768.0
    talk = [(round(t["start"] / 16000, 2), round(t["end"] / 16000, 2))
            for t in get_speech_timestamps(samples, VadOptions(
                threshold=0.5, min_speech_duration_ms=200, min_silence_duration_ms=300,
                speech_pad_ms=0))]
    if not want_words:
        return {"words": "", "stray": talk, "timed": []}
    options = dict(device="cpu", compute_type="int8", cpu_threads=3)
    try:
        model = WhisperModel(MODEL, local_files_only=True, **options)   # no call home per clip
    except Exception:  # noqa: BLE001 - not downloaded yet
        model = WhisperModel(MODEL, **options)
    # Every clip on its own: carrying the text over makes it "hear" what it expects.
    segments, _ = model.transcribe(samples, language=language or None, beam_size=5,
                                   condition_on_previous_text=False, word_timestamps=True)
    # Music and silence make it guess ("Thank you for watching!"), with low confidence.
    sure = [s for s in segments if s.no_speech_prob < 0.5 and s.avg_logprob > -0.9]
    timed = [(round(float(w.start), 2), round(float(w.end), 2), w.word)
             for s in sure for w in s.words or []]
    return {"words": " ".join(s.text.strip() for s in sure), "timed": timed,
            "stray": without_words(talk, [(a, b) for a, b, _ in timed])}


if __name__ == "__main__":
    print(json.dumps(_worker(sys.argv[1], "" if sys.argv[2] == "-" else sys.argv[2],
                             sys.argv[3] == "words")))

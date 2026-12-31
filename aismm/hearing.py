"""Listen to a finished clip and compare it with the lines it was meant to say.

Why: the video model fills pauses with invented speech. A live reel (2026-12-31) said its
Italian line, then "Mi raviavu tu com'a di l'uturrituna", then the rest of the line, and it
was published, because the agent cannot hear and nothing else listened. Asking the model
not to do it helps and does not settle it. This does: speech recognition on our own
machine, no API and no cost.

It runs in a SEPARATE process, one at a time: the recogniser needs about 700 MB, which must
go back to the machine afterwards, and a crash in it must not take the web server along.

It judges only what it can judge. Small mishearings are normal ("nufar" for "nufār"), so
the question is never "is every word right" but "are there words nobody wrote" and "is a
good part of the line missing". Anything unclear counts as fine: a second render costs money.
"""
from __future__ import annotations

import difflib
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import unicodedata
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


def enabled() -> bool:
    from .config import settings

    return settings.video_speech_check and importlib.util.find_spec("faster_whisper") is not None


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


def compare(written: str, heard: str) -> dict:
    """What was said that nobody wrote (``extra``), and how much is missing (``missing``)."""
    want, got = _words(written), _words(heard)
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
            extra.append(" ".join(got[b1:b2]))
        missing += max(a2 - a1 - (b2 - b1), 0)
    return {"extra": extra, "missing": missing / len(want) if want else 0.0}


def problem_with(scene: str, clip: bytes) -> str:
    """What is wrong with the speech in ``clip``, in words, or "" when it is fine.

    "" too when there is nothing to compare or the recogniser is not there or fails: this
    is a safety net, and a broken net must not stop a video.
    """
    written, language = script_of(scene)
    if not written or not enabled():
        return ""
    try:
        heard = listen(clip, language)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not listen to a clip, so its speech is unchecked: %s", exc)
        return ""
    if not heard:
        return ""           # sung, whispered or buried in music: cannot tell
    verdict = compare(written, heard)
    if verdict["extra"]:
        return f"it says words nobody wrote: \"{' ... '.join(verdict['extra'])}\""
    if verdict["missing"] >= _MISSING_SHARE:
        return f"part of the line is missing; it only says \"{heard}\""
    return ""


def listen(clip: bytes, language: str = "") -> str:
    """The words spoken in a clip, "" when there are none."""
    from . import video

    with tempfile.TemporaryDirectory() as folder:
        sound = os.path.join(folder, "sound.raw")
        source = os.path.join(folder, "clip.mp4")
        Path(source).write_bytes(clip)
        video.decode_sound(source, sound)
        with _ONE_AT_A_TIME:
            done = subprocess.run(
                [sys.executable, "-m", "aismm.hearing", sound, language],
                capture_output=True, timeout=_TIMEOUT_SECONDS,
                env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
    if done.returncode:
        raise RuntimeError(done.stderr.decode("utf-8", "replace").strip()[-300:])
    return json.loads(done.stdout.decode("utf-8").strip().splitlines()[-1])["text"]


def _worker(path: str, language: str) -> str:
    """Runs in the separate process: raw 16 kHz mono samples in, text out."""
    import numpy
    from faster_whisper import WhisperModel

    samples = numpy.fromfile(path, dtype="<i2").astype("float32") / 32768.0
    options = dict(device="cpu", compute_type="int8", cpu_threads=3)
    try:
        model = WhisperModel(MODEL, local_files_only=True, **options)   # no call home per clip
    except Exception:  # noqa: BLE001 - not downloaded yet
        model = WhisperModel(MODEL, **options)
    # Every clip on its own: carrying the text over makes it "hear" what it expects.
    segments, _ = model.transcribe(samples, language=language or None, beam_size=5,
                                   condition_on_previous_text=False)
    # Music and silence make it guess ("Thank you for watching!"), with low confidence.
    return " ".join(s.text.strip() for s in segments
                    if s.no_speech_prob < 0.5 and s.avg_logprob > -0.9)


if __name__ == "__main__":
    print(json.dumps({"text": _worker(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")}))

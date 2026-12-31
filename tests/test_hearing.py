"""Listening to clips: what counts as wrong, and what is done about it.

The transcripts are what the recogniser really returned for real clips (2026-12-31).
"""
import asyncio

import pytest

from aismm import hearing, video
from aismm.tools import sequence_tool, video_tool
from tests.test_video_sequence import _make, film  # noqa: F401 - fixture

DEDICA = ("Dedica dieci minuti, di giorno, alle tue preoccupazioni. Chiediti: c’è un piccolo "
          "passo concreto che posso fare?")


@pytest.mark.parametrize("written, heard", [
    (DEDICA, "Dedica dieci minuti, di giorno, alle tue preoccupazioni. Mi raviavu tu com'a di "
             "l'uturrituna che gli valve tu in litri li perrò naturazioni. Chiediti, c'è un "
             "piccolo passo concreto che posso fare."),
    ("Questo esercizio non funziona per tutti e non sostituisce un percorso.",
     "Questo esercizio non funziona per tutti e non farò la ciproccolica. Contrapponcerla per "
     "ora. Questo esercizio non funziona per tutti e non sostituisce un percorso."),
    ("The rain never stopped, and neither did I.",
     "The rain never stopped, and neither did I. Went red-east in the bloat words."),
])
def test_invented_words_are_caught(written, heard):
    assert hearing.compare(written, heard)["extra"]


@pytest.mark.parametrize("written, heard", [
    ("Questo libro era tuo. L'ho tenuto per dieci anni, e adesso te lo restituisco.",
     "Questo libro era tuo, l'ho tenuto per 10 anni e adesso te lo restituisco."),
    ("شب‌ها خوب نمی‌خوابی؟ گوشیتو بذار کنار. یک ساعت قبل از خواب.",
     "شبا خوب نمیخوابی گوشی تو بزار کنر یک ساعد قبل از خاب"),
    ("Mamma, ho paura del buio!", "Mamma ho paura del buio"),
])
def test_mishearing_is_not_a_problem(written, heard):
    verdict = hearing.compare(written, heard)
    assert not verdict["extra"] and verdict["missing"] < 0.4


def test_a_missing_half_is_a_problem():
    assert hearing.compare(DEDICA, "Dedica dieci minuti, di giorno.")["missing"] > 0.4


def test_the_script_is_the_tagged_words_and_their_language():
    scene = "She (S1) says: <d>[Italian] Ciao.</d> He (S2) says: <d>[Italian] Buongiorno.</d>"
    assert hearing.script_of(scene) == ("Ciao. Buongiorno.", "it")
    assert hearing.script_of("A quiet street.") == ("", "")


def test_a_broken_recogniser_never_stops_a_video(monkeypatch):
    monkeypatch.setattr(hearing, "enabled", lambda: True)

    def boom(*_a):
        raise RuntimeError("no model")
    monkeypatch.setattr(hearing, "listen", boom)
    assert hearing.problem_with("<d>[Italian] Ciao</d>", b"clip") == ""


LINE = "She (S1) says: <d>[Italian] {}</d>"


def test_a_clip_with_wrong_words_is_made_once_more_without_the_voice(film, monkeypatch):
    bad = [True]
    monkeypatch.setattr(hearing, "problem_with",
                        lambda scene, clip: "babble" if "due" in scene and bad and bad.pop() else "")
    result = _make([LINE.format("uno"), LINE.format("due")])
    first, second = film.of("due")
    assert first.voices and not second.voices
    assert second.images == first.images, "the cast still goes with it"
    assert "second try" in result["clips"][1]["how"]
    assert "speech_warning" not in result


def test_two_bad_tries_are_reported_and_the_good_clips_kept(film, monkeypatch):
    monkeypatch.setattr(hearing, "problem_with",
                        lambda scene, clip: "babble" if "due" in scene else "")
    result = _make([LINE.format("uno"), LINE.format("due"), LINE.format("tre")])
    assert len(film.of("due")) == 2, "a clip is never paid for a third time"
    assert "Do NOT publish" in result["speech_warning"]
    assert result["wrong_words"] == [{"clip": 2, "problem": "babble"}]
    kept = result["rendered_asset_paths"]
    assert kept[0] and kept[2] and kept[1] == ""


def test_one_clip_is_listened_to_as_well(monkeypatch, tmp_path):
    made = []

    async def render(request, **_kw):
        made.append(request)
        return b"clip", {"endpoint": "e"}
    monkeypatch.setattr(video_tool, "create_clip_with_failover", render)
    monkeypatch.setattr(video_tool, "save_bytes", lambda d, e: "/assets/x.mp4")
    monkeypatch.setattr(video_tool.video, "ffmpeg_available", lambda: False)
    monkeypatch.setattr(hearing, "problem_with", lambda scene, clip: "babble")
    result = asyncio.run(video_tool.perform_generate_video({}, LINE.format("ciao")))
    assert len(made) == 2 and "Do NOT publish" in result["speech_warning"]


# --- the voice sample --------------------------------------------------------------- #

def _levels(*parts):
    """``(seconds, dB)`` pairs as one reading per VOICE_STEP."""
    return [db for seconds, db in parts for _ in range(round(seconds / video.VOICE_STEP))]


def test_the_voice_sample_starts_with_the_voice_and_ends_in_a_pause():
    """The live clip: rain, a line with pauses in it, rain again."""
    start, end = video.speech_window(
        _levels((3.6, 46), (2.0, 70), (0.5, 48), (1.5, 72), (0.6, 47), (3.3, 70), (0.7, 45)), 8.0)
    assert 3.4 <= start <= 3.6 and 11.4 <= end <= 11.7


def test_a_long_line_is_cut_at_a_pause_not_in_a_word():
    start, end = video.speech_window(_levels((5.0, 70), (0.5, 45), (6.0, 70)), 8.0)
    assert start == 0 and 5.0 <= end <= 5.2


def test_speech_with_no_pause_is_simply_cut_at_the_limit():
    assert video.speech_window(_levels((12.0, 70)), 8.0) == (0.0, 8.0)

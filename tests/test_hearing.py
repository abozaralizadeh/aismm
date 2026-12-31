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


def test_a_clip_nobody_could_check_is_not_called_fine(monkeypatch):
    monkeypatch.setattr(hearing, "enabled", lambda: True)

    def boom(*_a, **_k):
        raise RuntimeError("no model")
    monkeypatch.setattr(hearing, "listen", boom)
    assert hearing.problem_with("<d>[Italian] Ciao</d>", b"clip") == hearing.UNCHECKED
    assert hearing.hush("A street.", b"clip") == b"clip"


def test_an_unchecked_clip_is_not_paid_for_twice_and_not_published(film, monkeypatch):
    monkeypatch.setattr(hearing, "problem_with", lambda scene, clip: hearing.UNCHECKED)
    result = _make(["She walks."])
    assert len(film.sent) == 1 and "Do NOT publish" in result["speech_warning"]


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


# --- clips with no line at all (the Audiology reel, 2026-12-31) ------------------------ #

SILENT = "She sits on the bed and turns her head slowly. No dialogue. Sound: quiet room tone."
TALK = hearing.Heard(stray=[(0.1, 1.2), (3.1, 4.6), (6.3, 7.5)])


@pytest.fixture
def ears(monkeypatch):
    """What the recogniser returns, set by the test."""
    heard = {"is": hearing.Heard()}
    monkeypatch.setattr(hearing, "enabled", lambda: True)
    monkeypatch.setattr(hearing, "listen", lambda *a, **k: heard["is"])
    return heard


def test_talk_in_a_clip_without_a_line_is_a_problem(ears):
    ears["is"] = TALK
    assert "no line" in hearing.problem_with(SILENT, b"clip")
    ears["is"] = hearing.Heard(stray=[(2.0, 2.4)])          # a sigh, a chair
    assert hearing.problem_with(SILENT, b"clip") == ""


def test_voices_the_scene_asks_for_are_left_alone(ears):
    ears["is"] = hearing.Heard(stray=[(1.0, 3.0)])
    laugh = "Children laugh in the distance."
    assert hearing.problem_with(laugh, b"clip") == "" and hearing.hush(laugh, b"clip") == b"clip"
    ears["is"] = TALK                                       # that is more than a laugh
    assert hearing.problem_with(laugh, b"clip")
    for cheerful in ("A cheerful woman walks.", "Birds sing.", "A crowd waits."):
        ears["is"] = hearing.Heard(stray=[(1.0, 3.0)])
        assert hearing.problem_with(cheerful, b"clip")
    assert hearing.problem_with("She sits, no laughing. Rain.", b"clip")


def test_talk_that_is_no_language_next_to_a_good_line_is_a_problem(ears):
    ears["is"] = hearing.Heard("Ciao a tutti", [(6.0, 8.0)])
    assert "no language" in hearing.problem_with(LINE.format("Ciao a tutti"), b"clip")
    ears["is"] = hearing.Heard("Ciao a tutti", [(6.0, 6.2)])
    assert hearing.problem_with(LINE.format("Ciao a tutti"), b"clip") == ""


def test_stray_talk_is_what_no_word_covers():
    assert hearing.without_words([(1.0, 4.0)], [(1.0, 2.0), (2.1, 4.0)]) == []
    assert hearing.without_words([(1.0, 2.0), (5.0, 7.0)], [(1.0, 2.0)]) == [(5.0, 7.0)]
    (start, end), = hearing.without_words([(1.0, 6.0)], [(1.0, 2.0)])
    assert start == pytest.approx(2.35, abs=.06) and end == pytest.approx(6.0, abs=.06)


def test_a_silent_clip_that_talks_twice_is_muted(film, ears, monkeypatch):
    ears["is"] = TALK

    def mute(clip, spans):
        assert spans == TALK.stray
        ears["is"] = hearing.Heard()
        return clip
    monkeypatch.setattr(video, "mute", mute)
    result = _make([SILENT])
    assert len(film.sent) == 2 and "muted" in result["clips"][0]["how"]
    assert "speech_warning" not in result


def test_a_clip_that_cannot_be_muted_is_reported(film, ears, monkeypatch):
    ears["is"] = TALK
    monkeypatch.setattr(video, "mute", lambda clip, spans: 1 / 0)
    assert "Do NOT publish" in _make([SILENT])["speech_warning"]


def test_only_the_invented_words_around_a_line_are_muted(ears, monkeypatch):
    """The Sahar reel: the line, four seconds of nonsense, the rest of the line."""
    muted = []
    monkeypatch.setattr(video, "mute", lambda clip, spans: muted.append(spans) or b"muted")
    said = "dedica dieci minuti mi raviavu tu coma di chiediti cosa fare".split()
    ears["is"] = hearing.Heard(" ".join(said), [(9.0, 10.0)],
                               [(i * 1.0, i + 0.9, w) for i, w in enumerate(said)])
    scene = LINE.format("Dedica dieci minuti. Chiediti cosa fare.")
    assert hearing.hush(scene, b"clip") == b"muted"
    assert muted == [[(9.0, 10.0), (3.0, 7.9)]]
    ears["is"] = hearing.Heard("dedica dieci minuti", [], [(0.0, 2.0, "Dedica dieci minuti.")])
    assert hearing.hush(LINE.format("Dedica dieci minuti."), b"clip") == b"clip"


def test_a_line_nobody_can_make_out_is_a_problem(ears):
    """Low confidence used to count as "cannot tell", so pure babble passed."""
    ears["is"] = hearing.Heard("", [(0.5, 4.0)])
    assert "not one word" in hearing.problem_with(LINE.format("Ciao a tutti"), b"clip")
    ears["is"] = hearing.Heard()
    assert "not said at all" in hearing.problem_with(LINE.format("Ciao a tutti"), b"clip")


def test_a_short_blip_in_a_silent_clip_is_muted_for_free(film, ears, monkeypatch):
    ears["is"] = hearing.Heard(stray=[(0.0, 0.5)])
    monkeypatch.setattr(video, "mute", lambda clip, spans: clip + b" muted")
    _make([SILENT, SILENT])
    assert len(film.sent) == 2, "no second render"


def test_a_file_known_to_be_wrong_is_never_reused(film):
    result = asyncio.run(sequence_tool.perform_create_sequence(
        {"bad_speech": {"/a/bad.mp4"}}, ["She walks."], rendered_asset_paths=["/a/bad.mp4"]))
    assert len(film.sent) == 1 and result["clips"][0]["how"] != "reused"


@pytest.mark.parametrize("scene", [
    # Both scenes as the agent wrote them, shortened.
    "The audiologist listens attentively, then explains with a gentle hand gesture. No dialogue.",
    "Two friends chat at a table.", "She answers the phone.", "A warm narrator explains why.",
])
def test_somebody_talking_with_no_words_is_refused_before_paying(film, scene):
    result = _make([scene])
    assert result["error"] == "speech_does_not_fit" and "<d>" in result["message"]
    assert film.sent == []


@pytest.mark.parametrize("scene", [
    SILENT, "Nobody on screen speaks and her lips never move.", "He walks on without talking.",
    "They don't speak. The kettle boils.", LINE.format("ciao") + " The doctor explains it.",
])
def test_scenes_that_are_really_silent_pass(film, scene):
    assert "error" not in _make([scene])


def test_the_agent_cannot_publish_a_video_that_says_wrong_words(monkeypatch):
    from agents.tool_context import ToolContext

    from aismm.tools import publish_tool
    published = []

    async def perform(state, caption, path, *a, **k):
        published.append(path)
        return {"status": "published"}
    monkeypatch.setattr(publish_tool, "perform_publish", perform)
    tool = publish_tool._make_publish({"bad_speech": {"/a/bad.mp4"}})

    def call(path):
        args = '{"caption": "c", "asset_path": "%s"}' % path
        context = ToolContext(context=None, tool_name="publish", tool_call_id="1",
                              tool_arguments=args)
        return asyncio.run(tool.on_invoke_tool(context, args))
    assert call("/a/bad.mp4")["error"] == "wrong_speech" and published == []
    assert call("/a/good.mp4")["status"] == "published"

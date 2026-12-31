"""Long videos from several clips: planning, what each clip is shown, and failures.

The rules pinned here come from test renders on Fal MiniMax H3 Max (see ``clip_prompt``):
cuts inside a clip, tagged lines, pictures with a job, and clips rendered in parallel once
what they depend on exists.
"""
import asyncio
import re
import json

import pytest

from aismm.tools import clip_prompt, sequence_tool
from aismm.tools.clip_prompt import (
    build_clip_prompt, late_cuts, plan_clip_lengths, plan_segments, speakers, tag_lines,
)
from aismm.tools.video_client import ClipRefused

A = "Neda with a calm voice (S1) says: <d>[Persian] سلام.</d>"
B = "Omid (S2) says: <d>[Persian] خوبی؟</d>"


# --- planning ------------------------------------------------------------------------- #

@pytest.mark.parametrize("target, lengths", [
    (60, [15, 15, 15, 15]), (40, [14, 13, 13]), (20, [10, 10]), (16, [8, 8]), (7, [7]), (1, [2])])
def test_every_length_is_hit_exactly_with_the_fewest_clips(target, lengths):
    plan = plan_segments(target)
    assert plan["scene_seconds"] == lengths and plan["clip_count"] == len(lengths)


def test_an_impossible_length_is_capped_and_said():
    plan = plan_segments(500)
    assert plan["total_seconds"] == 180 and "180s" in plan["note"]
    assert plan_segments(0)["scene_seconds"] == []


def test_the_words_set_the_length():
    plan = plan_clip_lengths(["one two three four five six seven eight nine ten", ""])
    first, second = plan["clips"]
    assert first["speech_seconds"] <= first["seconds"] * 0.85
    assert first["fills"] == "ok" and second["seconds"] == 6


def test_a_line_that_does_not_fit_is_flagged():
    plan = plan_clip_lengths(["word " * 20], None, [5])
    assert plan["clips"][0]["fills"] == "over" and "give it" in plan["note"]
    assert "split the line" in plan_clip_lengths(["word " * 60])["note"]


def test_an_empty_clip_is_flagged_unless_something_happens():
    assert plan_clip_lengths([""], [""], [12])["clips"][0]["fills"] == "under"
    assert plan_clip_lengths([""], ["she runs"], [12])["clips"][0]["fills"] == "ok"


def test_the_language_tag_is_not_counted_as_a_word():
    assert clip_prompt.estimate_speech_seconds("<d>[Persian] سلام</d>") \
        == clip_prompt.estimate_speech_seconds("سلام")


# --- one clip's prompt ---------------------------------------------------------------- #

def test_quoted_speech_becomes_a_tagged_line():
    """Plain double quotes are the model's notation for text on screen."""
    assert tag_lines('Pip says, "Ding!"') == "Pip says, <d>Ding!</d>"
    assert tag_lines("او می‌گوید «سلام»") == "او می‌گوید <d>سلام</d>"


def test_words_on_an_object_are_not_a_line():
    text = 'A shop with a sign reading "OPEN".'
    assert tag_lines(text) == text


def test_a_scene_already_tagged_is_left_alone():
    text = A + ' A book titled "Rain".'
    assert tag_lines(text) == text


def test_speakers_are_the_ones_with_a_line():
    assert speakers(A + " " + B + " " + A) == ["S1", "S2"]
    assert speakers("Neda (S1) walks away.") == []


def test_one_take_unless_the_scene_marks_its_cuts():
    assert clip_prompt.ONE_SHOT in build_clip_prompt("She walks.")
    cut = "She walks. [Shot 2] At 00:04.000, the camera cuts to her feet."
    assert clip_prompt.ONE_SHOT not in build_clip_prompt(cut)


def test_a_cut_written_without_its_marker_is_marked_not_forbidden():
    # From a real rehearsal: the scene asked for a cut and we added "no cuts" beside it.
    scene = ("Pupu points to the board. At 00:06.000, cut to a close view of the paw. "
             "At 00:10.500, the camera cuts to Pip.")
    prompt = build_clip_prompt(scene)
    assert "[Shot 2] At 00:06.000, the camera cuts to a close view" in prompt
    assert "[Shot 3] At 00:10.500, the camera cuts to Pip" in prompt
    assert clip_prompt.ONE_SHOT not in prompt
    assert clip_prompt.late_cuts(scene, 8) == ["[Shot 3] at 00:10.500"]
    also = clip_prompt.mark_cuts("Her ear, then cut at 00:05.000 to a side shot. At 0:08, cut to him.")
    assert "[Shot 2] At 00:05.000, the camera cuts to a side" in also and "[Shot 3] At 0:08" in also
    # No time given: nothing to mark, but the cut is still not forbidden.
    assert clip_prompt.ONE_SHOT not in build_clip_prompt("The camera tilts, then cuts to her face.")
    # A line that only talks about cutting is no cut, and a marked scene is left alone.
    assert clip_prompt.ONE_SHOT in build_clip_prompt("(S1) says: <d>[English] Cut to the chase</d>")
    marked = "She walks. [Shot 2] At 00:05.000, the camera cuts to the door."
    assert clip_prompt.mark_cuts(marked) == marked


def test_no_invented_words_after_a_line_and_none_in_a_silent_clip():
    assert clip_prompt.AFTER_THE_LINE in build_clip_prompt(A)
    assert clip_prompt.LIPS_CLOSED in build_clip_prompt("She walks.")
    # Whoever the style mentions: with no words written there is nothing to say.
    assert clip_prompt.LIPS_CLOSED in build_clip_prompt("The bell rings.", "A warm narrator.")


# --- the model's own format (MiniMax's h3-prompt-writing guide) ------------------------ #

VOICED = ("She walks. A calm narrator (S1) says in an off-screen voiceover: <d>[Italian] Ciao a "
          "tutti.</d> Sound: rain on glass. Music: soft piano.")


def fields(prompt):
    return re.findall(r"(?m)^([a-z_]+):", prompt)


def test_the_prompt_has_the_fields_the_model_was_trained_on():
    assert fields(build_clip_prompt(VOICED, "Film look.")) == [
        "integrated_multimodal_description", "overall_soundscape", "non_diegetic_music"]
    assert fields(build_clip_prompt(VOICED, "Film look.", pictures=["Image 1 is a still."])) == [
        "subject_definitions", "summary", "retention_analysis", "detailed_description",
        "overall_soundscape", "non_diegetic_music"]


def test_sound_and_music_go_in_their_own_fields():
    prompt = build_clip_prompt(VOICED)
    assert "\n\noverall_soundscape: rain on glass.\n\nnon_diegetic_music: soft piano." in prompt
    assert "Sound:" not in prompt and "Music:" not in prompt
    # A sound paragraph in the middle, before a cut, is found too; the shot after it stays.
    body, sound, _ = clip_prompt.split_sound("She sits. Ambient sound: carts.\n[Shot 2] At 00:05.000, x")
    assert body == "She sits. [Shot 2] At 00:05.000, x" and sound == "carts."


def test_there_is_always_a_soundscape_and_music_only_when_the_scene_says_so():
    """An empty soundscape gets filled with mumbling; music is the brief's decision."""
    prompt = build_clip_prompt("She walks.")
    assert "overall_soundscape: " + clip_prompt.PLAIN_SOUND in prompt
    assert "music" not in prompt
    assert "non_diegetic_music: N/A" in build_clip_prompt("She walks. Music: none.")


@pytest.mark.parametrize("scene", [
    A, VOICED, "She walks.", "She (S1) says: <d>[Italian] Uno.</d> He (S2) says: <d>[Italian] Due.</d>",
    "He writes about <d> tags. She (S1) says: <d>[English] Hi.</d>", "Loose </d> end.",
])
@pytest.mark.parametrize("pictures", [None, ["Image 1 is a still.", "Audio 1 is a sample of S1."]])
def test_speech_opens_once_per_line_and_always_closes(scene, pictures):
    """<d> is the token that starts speech. Our own rules once contained a loose one."""
    prompt = build_clip_prompt(scene, "Film look.", total=3, pictures=pictures)
    opened = 0
    for token in re.findall(r"</?d>", prompt):
        opened += 1 if token == "<d>" else -1
        assert opened in (0, 1)
    assert opened == 0
    assert prompt.count("<d>") == len(re.findall(r"<d>\[", scene))


def test_mouths_close_after_the_last_word_and_never_open_under_a_voiceover():
    prompt = build_clip_prompt(VOICED)
    assert f"</d> {clip_prompt.AFTER_A_VOICEOVER} {clip_prompt.AFTER_THE_LINE}" in prompt
    two = build_clip_prompt("She (S1) says: <d>[Italian] Uno.</d> He (S2) says: <d>[Italian] Due.</d>")
    assert two.count(clip_prompt.AFTER_THE_LINE) == 1
    assert two.index(clip_prompt.AFTER_THE_LINE) > two.index("Due.")


@pytest.mark.parametrize("scene, bad", [
    (A + " Sound: quiet voices of other people.", True), ("He cooks. Sound: a TV in the next room.", True),
    ("He cooks. Sound: rain, no voices.", False), ("A garden. Sound: birds singing.", False),
])
def test_background_voices_are_refused(scene, bad):
    assert bool(clip_prompt.speech_problem(scene, 12)) is bad


def test_the_cast_is_pinned_and_the_place_is_free():
    prompt = build_clip_prompt("She walks.", "Neda, 35.", total=2)
    assert "characters never change" in prompt and "place" in clip_prompt.CAST_CONTRACT
    assert "characters never change" not in build_clip_prompt("She walks.", "Neda, 35.")


def test_cuts_after_the_end_are_found():
    scene = "A. [Shot 2] At 00:05.000, cuts. [Shot 3] at 00:09.5, cuts."
    assert late_cuts(scene, 9) == ["[Shot 3] at 00:09.5"] and late_cuts(scene, 10) == []


# --- a whole sequence ----------------------------------------------------------------- #

def scene_in(prompt):
    """The scene as the test wrote it, without what the builder adds around it."""
    text = prompt.split(clip_prompt.NO_TEXT + " ", 1)[1].split("\n\noverall_soundscape", 1)[0]
    for added in (clip_prompt.LIPS_CLOSED, clip_prompt.AFTER_THE_LINE):
        text = text.replace(added, "")
    return text.strip()


class Film:
    """A fake model: keeps each request by clip, in the order they were sent."""

    def __init__(self):
        self.sent, self.refuse, self.running, self.most = [], None, 0, 0

    async def render(self, request, **_kw):
        self.sent.append(request)
        self.running += 1
        self.most = max(self.most, self.running)
        await asyncio.sleep(0.01)
        self.running -= 1
        if self.refuse:
            self.refuse(request)
        return f"clip:{scene_in(request.prompt)}".encode(), {"endpoint": "https://e"}

    def of(self, words: str):
        return [r for r in self.sent if words in scene_in(r.prompt)]


@pytest.fixture()
def film(monkeypatch):
    fake, saved = Film(), {}

    def save(data, ext):
        path = f"/assets/{len(saved)}.{ext}"
        saved[path] = data
        return path

    monkeypatch.setattr(sequence_tool, "create_clip_with_failover", fake.render)
    monkeypatch.setattr(sequence_tool, "save_bytes", save)
    monkeypatch.setattr(sequence_tool, "read_bytes", lambda p: saved[p])
    monkeypatch.setattr(sequence_tool, "public_url", lambda p: f"https://host{p}")
    monkeypatch.setattr(sequence_tool, "load_picture",
                        lambda p: (f"pic:{p}".encode(), "") if p else (None, ""))
    monkeypatch.setattr(sequence_tool.media, "opening_frame", lambda d, a: b"open:" + d)
    v = sequence_tool.video
    monkeypatch.setattr(v, "ffmpeg_available", lambda: True)
    monkeypatch.setattr(v, "duration_seconds", lambda c: 8.1)
    monkeypatch.setattr(v, "frame_size", lambda c: "768x1344")
    monkeypatch.setattr(v, "extract_still", lambda c, at: b"still of " + c)
    monkeypatch.setattr(v, "extract_last_frame", lambda c: b"end of " + c)
    monkeypatch.setattr(v, "extract_voice", lambda c, s: b"voice of " + c)
    monkeypatch.setattr(v, "concat_clips", lambda clips, size: b"+".join(clips))
    fake.saved = saved
    return fake


def _make(scenes, **kw):
    return asyncio.run(sequence_tool.perform_create_sequence({}, scenes, **kw))


def test_the_clips_are_merged_in_story_order(film):
    result = _make(["one", "two", "three"])
    assert film.saved[result["asset_path"]] == b"clip:one+clip:two+clip:three"
    assert result["clips_merged"] == 3 and result["duration_seconds"] == 8.1


def test_every_later_clip_is_shown_clip_one(film):
    """What replaced remix. EVERY one: two clips asking at the same moment once left the
    second with no pictures at all."""
    _make(["one", "two", "three", "four"])
    assert film.of("one")[0].images == ()
    for name in ("two", "three", "four"):
        request = film.of(name)[0]
        assert request.images == (b"still of clip:one",) * 2, name
        assert "still from an earlier clip" in request.prompt


def test_later_clips_render_at_the_same_time(film):
    _make(["one", "two", "three", "four"])
    assert film.most == 3


def test_the_cast_goes_with_every_clip(film):
    _make(["one", "two"], cast_asset_paths=["sheet"])
    one, two = film.of("one")[0], film.of("two")[0]
    assert one.images == (b"pic:sheet",)
    assert two.images == (b"pic:sheet", b"still of clip:one")
    assert two.prompt.index("Image 1 is a character") < two.prompt.index("Image 2 is a still")


def test_a_clip_can_have_its_own_picture(film):
    _make(["one", "two"], reference_asset_paths=["", "panel"])
    assert film.of("two")[0].images[0] == b"pic:panel"
    _make(["uno", "due"], reference_asset_paths=["p1", ""], reference_use="opening")
    uno = film.of("uno")[0]
    assert uno.first_frame == b"open:pic:p1" and uno.images == ()


def test_continue_starts_on_the_last_frame_and_waits_for_it(film):
    _make(["one", "two", "three"], scene_continuity=["", "", "continue"])
    three = film.of("three")[0]
    assert three.first_frame == b"end of clip:two" and "do not restart" in three.prompt
    assert film.of("two")[0].first_frame is None


def test_a_speaker_keeps_their_voice(film):
    _make(["one " + A, "two " + B, "three " + A + B, "four"])
    assert film.of("one")[0].voices == () and film.of("two")[0].voices == ()
    three = film.of("three")[0]
    assert len(three.voices) == 2 and three.voices[0].startswith(b"voice of clip:one")
    assert "Audio 1 is a sample of S1" in three.prompt and "Audio 2 is a sample of S2" in three.prompt
    assert film.of("four")[0].voices == ()


def test_a_clip_where_two_people_talk_is_no_voice_sample(film):
    _make(["one " + A + B, "two " + A])
    assert film.of("two")[0].voices == ()


def test_a_refused_picture_is_asked_about_and_nothing_is_lost(film):
    def refuse(request):
        if b"pic:bad" in request.images:
            raise ClipRefused("content_policy_violation", "flagged", "reference_image_urls")

    film.refuse = refuse
    scenes = ["one", "two", "three"]
    asked = _make(scenes, reference_asset_paths=["", "bad", ""])
    assert asked["error"] == "reference_refused"
    assert asked["refused"][0]["clip"] == 2 and "flagged" in asked["refused"][0]["reason"]
    kept = asked["rendered_asset_paths"]
    assert kept[1] == "" and kept[0] and kept[2]

    film.sent.clear()
    again = _make(scenes, reference_asset_paths=["", "good", ""], rendered_asset_paths=kept)
    assert len(film.sent) == 1, "only the missing clip is paid for"
    assert film.sent[0].images[0] == b"pic:good" and b"still of clip:one" in film.sent[0].images
    assert [c["how"] for c in again["clips"]][::2] == ["reused", "reused"]


def test_fallback_makes_the_clip_without_the_refused_picture(film):
    def refuse(request):
        if b"pic:bad" in request.images:
            raise ClipRefused("content_policy_violation", "flagged", "reference_image_urls")

    film.refuse = refuse
    result = _make(["one", "two"], reference_asset_paths=["", "bad"],
                   on_reference_refused="fallback")
    assert result["clips_merged"] == 2 and "clip 2" in result["reference_notes"][0]


def test_our_own_stills_being_refused_never_bothers_the_agent(film):
    def refuse(request):
        if request.images:
            raise ClipRefused("content_policy_violation", "flagged", "reference_image_urls")

    film.refuse = refuse
    result = _make(["one", "two"])
    assert result["clips_merged"] == 2 and film.of("two")[-1].images == ()


def test_one_bad_clip_is_a_gap_and_can_be_repaired(film):
    def refuse(request):
        if "two" in request.prompt:
            raise ClipRefused("content_policy_violation", "flagged", "prompt")

    film.refuse = refuse
    result = _make(["one", "two", "three"])
    assert film.saved[result["asset_path"]] == b"clip:one+clip:three"
    assert result["failed_clips"][0]["clip"] == 2 and "2 of 3" in result["warning"]
    assert result["rendered_asset_paths"][1] == "" and result["rendered_asset_paths"][0]


def test_a_dead_pool_stops_early_and_shows_the_whole_diagnosis(film):
    def refuse(request):
        raise RuntimeError("r0: its api-key is rejected\nr1: no deployment")

    film.refuse = refuse
    result = _make([f"scene {i}" for i in range(12)])
    assert result["error"] == "video_generation_failed" and "r1: no deployment" in result["message"]
    assert len(film.sent) < 12


def test_a_video_whose_wording_was_refused_is_not_a_broken_service(film):
    def refuse(request):
        raise ClipRefused("content_policy_violation", "flagged", "prompt")

    film.refuse = refuse
    assert _make(["one", "two"])["error"] == "video_refused"


def test_mistakes_are_caught_before_anything_is_paid_for(film):
    late = _make(["one", "two [Shot 2] At 00:09.000, cut"], scene_seconds=[8, 8])
    assert late["error"] == "cut_past_the_end" and "clip 2 (8s)" in late["message"]
    assert _make([])["error"] == "no_scenes"
    assert _make(["x"] * 13)["error"] == "too_many_scenes"
    assert film.sent == []


def test_only_a_broken_service_counts_toward_the_breaker(monkeypatch):
    from aismm.models import Instruction
    from tests.test_video_style import _invoke

    answers = iter(["reference_refused", "cut_past_the_end", "video_refused",
                    "video_generation_failed"])

    async def fake(state, scenes, **_kw):
        return {"error": next(answers)}

    monkeypatch.setattr(sequence_tool, "perform_create_sequence", fake)
    monkeypatch.setattr(sequence_tool.video_config, "enabled", lambda: True)
    state = {"instruction": Instruction(name="I")}
    tool = sequence_tool._make_create_sequence(state)
    counts = []
    for _ in range(4):
        _invoke(tool, scenes=[A])
        counts.append(state.get("video_failures", 0))
    assert counts == [0, 0, 0, 1]


def test_the_tool_schemas_offer_no_sora_controls():
    from unittest import mock

    with mock.patch.object(sequence_tool.video_config, "enabled", lambda: True):
        tool = sequence_tool._make_create_sequence({})
    text = json.dumps(tool.params_json_schema) + tool.description
    assert "cast_asset_paths" in text
    assert "remix" not in text.lower() and "sora" not in text.lower()


def test_a_cut_asked_for_in_italian_is_not_forbidden():
    """A live reel wrote its cuts as "stacco" and every clip went out with "no cuts"."""
    prompt = clip_prompt.build_clip_prompt("Piano medio, poi stacco ravvicinato sulla mano.")
    assert clip_prompt.ONE_SHOT not in prompt
    assert clip_prompt.ONE_SHOT in clip_prompt.build_clip_prompt("Un tavolo. Staccionata verde.")


# --- what the rehearsals of the psychologist reel wrote (2026-12-31) ------------------- #

VOICEOVER = "The narrator (S1) says: <d>[Italian] Appoggia i piedi a terra e guarda intorno.</d>"


def test_a_line_repeated_in_every_shot_is_refused_before_anything_is_paid_for(film):
    result = _make([VOICEOVER + " [Shot 2] At 00:05.000, the camera cuts to her shoes. " + VOICEOVER])
    assert result["error"] == "speech_does_not_fit" and "ONCE" in result["message"]
    assert film.sent == []


def test_more_words_than_the_clip_can_hold_are_refused(film):
    result = _make(["(S1) says: <d>[Italian] " + "parola " * 40 + "</d>"], scene_seconds=[10])
    assert "40 words" in result["message"] and film.sent == []


def test_a_short_word_may_come_back(film):
    assert "error" not in _make(["(S1) says: <d>No, no!</d> Then (S1) says: <d>No, no!</d>"])


def test_a_speaker_without_brackets_still_keeps_their_voice(film):
    _make(["one. The narrator, always S1, says: <d>[Italian] Uno S2.</d>",
           "two. The same narrator, always S1, says: <d>[Italian] Due.</d>"])
    assert film.of("two")[0].voices, "clip 2 gets the voice of clip 1"
    assert "always (S1)" in film.of("two")[0].prompt
    assert "Uno S2." in film.of("one")[0].prompt, "the words themselves are never touched"


def test_arguments_sent_as_scenes_are_not_rendered(film):
    result = _make(["She walks.", "scene_seconds [15,15,15]", "portrait", "look", "false"])
    assert result["error"] == "arguments_in_scenes" and film.sent == []
    assert "error" not in _make(["Portrait of a woman by the window.", "Look at the sea: waves."])

"""What a video SOUNDS like is decided by the instruction, never by our prompt or code.

Reported as "why are all the recent videos silent?". The brief had asked for almost no
speech and never mentioned music, and our own guidance had quietly filled that gap with "no
sound". A first fix swung the other way and added music from code. The operator's
correction: music is a creative choice and belongs in the brief. So the rule pinned here is
neutrality. Our text only decides about WORDS (nobody invents any) and says nothing that
adds or rules out music.
"""
from aismm.agent import prompts
from aismm.tools import clip_prompt, sequence_tool, video_tool

STYLE = "Stylised preschool cartoon animals, cozy meadow beside a stream."
SILENT = "The snail crosses the pebble bridge."
TALKING = "The snail (S1) says: <d>[English] Almost there!</d>"


def _text(s: str) -> str:
    return " ".join(s.split()).lower()


def test_code_adds_no_sound_of_its_own():
    """The prompt the model gets says nothing about music, either way."""
    for scene in (SILENT, TALKING):
        for kwargs in ({}, {"continues": True}, {"opens_on_picture": True}):
            prompt = clip_prompt.build_clip_prompt(
                scene, STYLE, total=5, pictures=[sequence_tool.CAST_ROLE.format(n=1),
                                                 sequence_tool.ANCHOR_ROLE.format(n=2),
                                                 video_tool.LOOK_ROLE.format(n=3)], **kwargs)
            for word in ("music", "soundtrack", "sound effect", "ambient", "silent"):
                assert word not in prompt.lower(), (kwargs, word)


def test_a_voice_sample_brings_only_the_voice():
    """The sample is another clip's sound: its words and music must not come with it."""
    assert "never repeat its words, music or background" in sequence_tool.VOICE_ROLE


def test_the_prompt_sends_sound_decisions_to_the_brief():
    text = _text(prompts.MANAGER_INSTRUCTIONS)
    assert "a shot you give no line to is silent" not in text
    assert "is not a decision about music or sound effects" in text
    assert "do not add or rule out what it does not mention" in text
    # It must not impose a house default either way.
    assert "a quiet video still has music" not in text
    assert "only a brief that explicitly says" not in text


def test_the_prompt_still_honours_the_briefs_exact_speech_allowance():
    text = _text(prompts.MANAGER_INSTRUCTIONS)
    assert "one shot gets a few words" in text

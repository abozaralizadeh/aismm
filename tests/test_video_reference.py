"""Building a video FROM a picture, and handling clips without damaging them.

Reported after a reel run: asked to use the account's own photos as reference images, the
agent described them in words, because neither video tool accepted an image. A picture
must reach the model as a picture. Also here: taking frames and sound out of a clip, and a
merge that must not rotate or stretch one.
"""
import asyncio
import io
import subprocess

import pytest
from PIL import Image

from aismm import media, video
from aismm.tools import video_client, video_config, video_tool
from aismm.tools.video_client import ClipRefused


def _picture(size=(1080, 1080), colour=(200, 30, 30), kind="JPEG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, kind)
    return buffer.getvalue()


def _size(data: bytes) -> tuple[int, int]:
    return Image.open(io.BytesIO(data)).size


# --- preparing a picture ------------------------------------------------------------- #

@pytest.mark.parametrize("source", [(1080, 1080), (6000, 3000), (40, 40), (300, 3000),
                                    (3000, 200)])
def test_any_picture_ends_up_inside_the_models_limits(source):
    width, height = _size(media.reference_jpeg(_picture(source, kind="PNG")))
    assert min(width, height) >= 256 and max(width, height) <= 1600
    assert 0.4 <= width / height <= 2.5


def test_a_reference_is_never_cropped_or_stretched():
    out = Image.open(io.BytesIO(media.reference_jpeg(_picture((1000, 500))))).convert("RGB")
    assert out.size == (1000, 500) and out.getpixel((2, 2))[0] > 150


def test_an_opening_picture_gets_exactly_the_clips_shape():
    width, height = _size(media.opening_frame(_picture((1024, 1536)), "9:16"))
    assert abs(width / height - 9 / 16) < 0.005


def test_a_picture_of_another_shape_cannot_open_a_clip():
    """Letterboxed, it would put black bars in the video; cropped, it loses the subject."""
    assert media.opening_frame(_picture((1536, 1024)), "9:16") is None


def test_loading_a_reference_reports_why_it_cannot_be_used(tmp_path):
    assert video_client.load_picture("") == (None, "")
    data, why = video_client.load_picture("/nowhere/x.png")
    assert data is None and "save_media" in why
    clip = tmp_path / "x.mp4"
    clip.write_bytes(b"\0\0\0\x18ftypmp42")
    assert video_client.load_picture(str(clip)) == (
        None, "A reference must be an image, not a video.")


# --- generate_video ------------------------------------------------------------------- #

@pytest.fixture()
def model(monkeypatch):
    """Record the requests a tool makes, without touching the API."""
    sent = []

    async def render(request, **_kw):
        sent.append(request)
        return b"MP4", {"endpoint": "https://r0"}

    monkeypatch.setattr(video_tool, "create_clip_with_failover", render)
    monkeypatch.setattr(video_tool, "save_bytes", lambda data, ext: f"/assets/x.{ext}")
    monkeypatch.setattr(video_tool, "public_url", lambda p: f"https://host{p}")
    monkeypatch.setattr(video_tool.video, "ffmpeg_available", lambda: False)
    return sent


@pytest.fixture()
def photo(tmp_path):
    path = tmp_path / "photo.png"
    path.write_bytes(_picture((1080, 1920), kind="PNG"))
    return str(path)


def _run(state=None, prompt='Neda (S1) says: <d>[English] Hello.</d>', **kw):
    return asyncio.run(video_tool.perform_generate_video(state if state is not None else {},
                                                         prompt, **kw))


def test_the_real_picture_reaches_the_model(model, photo):
    result = _run(reference_asset_path=photo)
    assert model[0].route == "reference-to-video" and model[0].images[0][:2] == b"\xff\xd8"
    assert "Image 1" in model[0].prompt and result["reference_used"] == "look"


def test_a_picture_can_open_the_clip(model, photo):
    result = _run(reference_asset_path=photo, reference_use="opening")
    assert model[0].route == "image-to-video" and not model[0].images
    assert result["reference_used"] == "opening"


def test_a_wrong_shape_falls_back_to_the_look_and_says_so(model, tmp_path):
    wide = tmp_path / "wide.png"
    wide.write_bytes(_picture((1600, 900), kind="PNG"))
    result = _run(reference_asset_path=str(wide), reference_use="opening")
    assert model[0].first_frame is None and len(model[0].images) == 1
    assert "shape" in result["reference_note"]


def test_a_missing_reference_does_not_stop_the_clip(model):
    result = _run(reference_asset_path="/nowhere/x.png")
    assert result["asset_path"] and result["reference_used"] == "none"
    assert "No asset" in result["reference_note"]


def test_a_refusal_is_a_question_not_a_broken_service(monkeypatch, model, photo):
    async def refuse(request, **_kw):
        raise ClipRefused("content_policy_violation", "flagged", "reference_image_urls")

    monkeypatch.setattr(video_tool, "create_clip_with_failover", refuse)
    state = {}
    result = _run(state, reference_asset_path=photo)
    assert result["error"] == "video_refused" and "picture" in result["message"]
    assert "flagged" in result["reason"], "the model's own words, never a diagnosis of ours"
    assert not state.get("video_failures")


def test_a_broken_service_trips_the_breaker_after_two(monkeypatch, model):
    async def broken(request, **_kw):
        raise RuntimeError("down")

    monkeypatch.setattr(video_tool, "create_clip_with_failover", broken)
    state = {}
    assert [_run(state)["error"] for _ in range(3)] == [
        "video_generation_failed", "video_generation_failed", "video_circuit_open"]


def test_a_cut_after_the_end_is_caught_before_paying(model):
    result = _run(prompt="A street. [Shot 2] At 00:09.000, the camera cuts to a dog.", seconds=8)
    assert result["error"] == "cut_past_the_end" and model == []


# --- frames and sound out of a clip --------------------------------------------------- #

pytestmark_ffmpeg = pytest.mark.skipif(not video.ffmpeg_available(),
                                       reason="imageio-ffmpeg not installed")


def _red_then_blue(tmp_path) -> bytes:
    """2.8 seconds of red, 0.2 of blue, with a tone."""
    path = tmp_path / "rb.mp4"
    subprocess.run([video.ffmpeg_exe(), "-y", "-f", "lavfi", "-i", "color=red:s=320x576:d=2.8:r=24",
                    "-f", "lavfi", "-i", "color=blue:s=320x576:d=0.2:r=24",
                    "-f", "lavfi", "-i", "sine=440:d=3", "-filter_complex",
                    "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-map", "2:a",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                   capture_output=True, check=True)
    return path.read_bytes()


@pytestmark_ffmpeg
def test_the_last_frame_is_really_the_last(tmp_path):
    """It used to be a frame from a second before the end, so a continued clip replayed it."""
    clip = _red_then_blue(tmp_path)
    red, _, blue = Image.open(io.BytesIO(video.extract_last_frame(clip))).getpixel((100, 100))
    assert blue > 150 and red < 100
    red, _, blue = Image.open(io.BytesIO(video.extract_still(clip, 1.0))).getpixel((100, 100))
    assert red > 150 and blue < 100


@pytestmark_ffmpeg
def test_size_and_voice_sample_come_out_of_a_clip(tmp_path):
    clip = _red_then_blue(tmp_path)
    assert video.frame_size(clip) == "320x576"
    assert 1.8 < video.duration_seconds(video.extract_voice(clip, 2.0)) < 2.3
    assert video.frame_size(b"not a video") == ""


# --- merging must not rotate or stretch ----------------------------------------------- #

def _make_clip(tmp_path, name, size, rotate=None) -> str:
    path = tmp_path / name
    subprocess.run([video.ffmpeg_exe(), "-y", "-f", "lavfi", "-i",
                    f"testsrc=size={size}:rate=30:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                   capture_output=True, check=True)
    if rotate:
        rotated = tmp_path / f"rot_{name}"
        subprocess.run([video.ffmpeg_exe(), "-y", "-display_rotation", str(rotate),
                        "-i", str(path), "-c", "copy", str(rotated)],
                       capture_output=True, check=True)
        return str(rotated)
    return str(path)


def _first_frame(data: bytes, tmp_path) -> Image.Image:
    clip = tmp_path / "merged.mp4"
    clip.write_bytes(data)
    frame = tmp_path / "frame.png"
    subprocess.run([video.ffmpeg_exe(), "-y", "-i", str(clip), "-frames:v", "1", str(frame)],
                   capture_output=True, check=True)
    return Image.open(frame).convert("RGB")


@pytestmark_ffmpeg
def test_a_rotated_clip_comes_out_upright(tmp_path):
    """Reported: some merged clips were lying on their side.

    A 360x640 source flagged 90 degrees is DISPLAYED as 640x360 landscape, so in
    a 720x1280 portrait frame it must letterbox. Filling the frame would mean the
    rotation was never applied; the pixels would be sideways.
    """
    source = _make_clip(tmp_path, "p.mp4", "360x640", rotate=90)
    merged = video.concat_clips([open(source, "rb").read()], "720x1280")
    image = _first_frame(merged, tmp_path)
    width, height = image.size
    black = lambda y: all(sum(image.getpixel((x, y))) < 30 for x in range(0, width, 40))
    assert (width, height) == (720, 1280)
    assert black(5) and black(height - 6)              # letterboxed = rotated correctly
    assert not black(height // 2)


@pytestmark_ffmpeg
def test_the_merged_file_carries_no_rotation_flag(tmp_path):
    """If it survives, the player rotates the already-upright picture again."""
    source = _make_clip(tmp_path, "p.mp4", "360x640", rotate=90)
    merged = video.concat_clips([open(source, "rb").read()], "720x1280")
    path = tmp_path / "out.mp4"
    path.write_bytes(merged)
    info = subprocess.run([video.ffmpeg_exe(), "-i", str(path)],
                          capture_output=True, text=True).stderr.lower()
    assert "displaymatrix" not in info


@pytestmark_ffmpeg
def test_a_landscape_clip_is_letterboxed_not_squashed(tmp_path):
    """Mixing a saved post with a generated clip must not distort either."""
    source = _make_clip(tmp_path, "l.mp4", "640x360")
    merged = video.concat_clips([open(source, "rb").read()], "720x1280")
    image = _first_frame(merged, tmp_path)
    width, height = image.size
    black = lambda y: all(sum(image.getpixel((x, y))) < 30 for x in range(0, width, 40))
    assert black(5) and black(height - 6)


@pytestmark_ffmpeg
def test_a_clip_already_at_the_target_size_is_not_padded(tmp_path):
    """generated clips are generated at the target size; they must be untouched."""
    source = _make_clip(tmp_path, "s.mp4", "720x1280")
    merged = video.concat_clips([open(source, "rb").read()], "720x1280")
    image = _first_frame(merged, tmp_path)
    width, height = image.size
    black = lambda y: all(sum(image.getpixel((x, y))) < 30 for x in range(0, width, 40))
    assert not black(5) and not black(height - 6)

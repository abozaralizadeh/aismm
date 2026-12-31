"""ffmpeg helpers for stitching generated clips into one video.

Ported from ``SandBox/GenBox/newsvideo/mux.py`` and generalised: the target size
is a parameter rather than a module constant, so one deployment can produce
portrait Reels and landscape YouTube from the same code.

Uses **imageio-ffmpeg's bundled static binary**, so a deploy is still just
``pip install`` — no apt, no system ffmpeg. Everything here is blocking and CPU
bound; callers run it through ``asyncio.to_thread``.

Two details that are not optional:

* **Every clip is re-encoded to identical parameters before concatenation.** The
  concat demuxer stream-copies, so mismatched fps / sample rate / channel layout
  produces a file that plays only the first clip, or plays with no audio. The
  model's clips are consistent today, but a clip saved from the web
  (``save_media``) is not.
* **A clip with no audio track gets silence.** Concatenating a silent clip with a
  clip that has audio drops the audio stream entirely for the rest of the video.
"""
from __future__ import annotations

import array
import logging
import math
import os
import re
import subprocess
import tempfile

logger = logging.getLogger("aismm.video")

# Uniform encode parameters so the concat demuxer can stream-copy.
FPS = 24                          # the video model's own rate; 30 would repeat frames
SAMPLE_RATE = "44100"
CHANNELS = "2"
VOICE_RATE = 16000
VOICE_STEP = 0.05                 # seconds per loudness reading
_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)")


def ffmpeg_available() -> bool:
    try:
        ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return False
    return True


def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args: list[str]) -> subprocess.CompletedProcess:
    result = subprocess.run(args, capture_output=True)
    if result.returncode != 0:
        tail = (result.stderr or b"").decode("utf-8", "replace")[-600:]
        raise RuntimeError(f"ffmpeg failed: {tail}")
    return result


def _probe(path: str) -> bytes:
    """``ffmpeg -i`` with no output exits non-zero but prints stream info to stderr.

    imageio-ffmpeg ships ffmpeg but not ffprobe, so this is how we inspect a file.
    """
    return subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", path],
                          capture_output=True).stderr or b""


def has_audio(path: str) -> bool:
    return b"Audio:" in _probe(path)


def duration_seconds(clip_bytes: bytes) -> float:
    """Length of a clip in seconds, or 0.0 when ffmpeg can't tell."""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "probe.mp4")
        with open(path, "wb") as handle:
            handle.write(clip_bytes)
        match = _DURATION.search(_probe(path).decode("utf-8", "replace"))
    if not match:
        return 0.0
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _from_clip(clip_bytes: bytes, suffix: str, *args: str, before: tuple[str, ...] = ()) -> bytes:
    """Run ffmpeg over a clip held in memory and return the file it wrote."""
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "in.mp4")
        output = os.path.join(directory, f"out{suffix}")
        with open(source, "wb") as handle:
            handle.write(clip_bytes)
        _run([ffmpeg_exe(), "-y", *before, "-i", source, *args, output])
        with open(output, "rb") as handle:
            return handle.read()


def mute(clip_bytes: bytes, spans: list[tuple[float, float]]) -> bytes:
    """The clip with its sound off during ``spans`` (seconds). The picture is not touched."""
    during = "+".join(f"between(t,{max(a - 0.08, 0):.2f},{b + 0.08:.2f})" for a, b in spans)
    return _from_clip(clip_bytes, ".mp4", "-c:v", "copy", "-af", f"volume=enable='{during}':volume=0")


def frame_size(clip_bytes: bytes) -> str:
    """The clip's picture size as "WxH", or "" when ffmpeg can't tell."""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "probe.mp4")
        with open(path, "wb") as handle:
            handle.write(clip_bytes)
        match = re.search(rb"Video:.*?\b(\d{2,5}x\d{2,5})\b", _probe(path))
    return match.group(1).decode() if match else ""


def extract_last_frame(clip_bytes: bytes) -> bytes:
    """The clip's FINAL frame as JPEG: what the next clip starts on when it continues.

    Decodes the last half second and keeps overwriting one file, so it ends on the real
    last frame. Seeking to "one second before the end" and taking a frame, as this did
    before, made the next clip replay that second.
    """
    return _from_clip(clip_bytes, ".jpg", "-update", "1", "-q:v", "2", before=("-sseof", "-0.5"))


def extract_still(clip_bytes: bytes, at_seconds: float) -> bytes:
    """One frame of the clip as JPEG, to show a later clip what this one looks like."""
    return _from_clip(clip_bytes, ".jpg", "-frames:v", "1", "-q:v", "2",
                      before=("-ss", f"{max(at_seconds, 0):.2f}"))


def decode_sound(source: str, output: str) -> None:
    """The sound of a file as raw 16 kHz mono 16-bit samples, which need no library to read."""
    _run([ffmpeg_exe(), "-y", "-i", source, "-vn", "-ac", "1", "-ar", str(VOICE_RATE),
          "-f", "s16le", output])


def speech_window(levels: list[float], longest: float) -> tuple[float, float]:
    """``(start, end)`` in seconds of the stretch to use as a voice sample.

    ``levels`` is the loudness of each ``VOICE_STEP`` of the clip, in dB. The stretch starts
    where somebody starts talking and ends in a PAUSE, never in the middle of a word.
    """
    if not levels:
        return 0.0, 0.0
    # Against this clip's own loud parts: some clips are quiet all over.
    floor = sorted(levels)[int(len(levels) * 0.95)] - 18
    loud = [level > floor for level in levels]
    start = next((i for i in range(len(loud)) if sum(loud[i:i + 5]) >= 4), 0)
    last = min(len(loud), start + int(longest / VOICE_STEP))
    end, pause = last, int(0.25 / VOICE_STEP)
    for i in range(last, start + int(2 / VOICE_STEP), -1):
        if loud[i - 1] and not any(loud[i:i + pause]):
            end = i + 2                          # keep the end of the last sound
            break
    return max(start - 2, 0) * VOICE_STEP, min(end, len(loud)) * VOICE_STEP


def extract_voice(clip_bytes: bytes, seconds: float) -> bytes:
    """Up to ``seconds`` of the speech in a clip as MP3, as a sample of who speaks in it.

    It used to be simply the first seconds. In a live reel that was 3.6 seconds of rain and
    then a sentence cut in half, and both clips given that sample invented words in the
    pauses of their own lines.
    """
    with tempfile.TemporaryDirectory() as directory:
        source, raw = os.path.join(directory, "in.mp4"), os.path.join(directory, "in.raw")
        with open(source, "wb") as handle:
            handle.write(clip_bytes)
        decode_sound(source, raw)
        samples = array.array("h")
        with open(raw, "rb") as handle:
            samples.frombytes(handle.read())
    size = int(VOICE_RATE * VOICE_STEP)
    levels = [10 * math.log10(sum(s * s for s in samples[i:i + size]) / size + 1)
              for i in range(0, len(samples) - size + 1, size)]
    start, end = speech_window(levels, seconds)
    if end - start < 2:                          # the model takes nothing shorter
        start, end = 0.0, seconds
    return _from_clip(clip_bytes, ".mp3", "-ss", f"{start:.2f}", "-t", f"{end - start:.2f}",
                      "-vn", "-b:a", "128k")


def _normalize(source: str, destination: str, size: str) -> None:
    """Re-encode one clip to uniform H.264/AAC at ``size``, adding silence if mute.

    Two things beyond the re-encode, both about clips the model did not make
    (anything ``save_media`` pulled off the web or a phone):

    **Rotation is baked in, and the flag is cleared.** A portrait video shot on a
    phone is usually stored landscape with a 90° display matrix that the player
    applies. ffmpeg autorotates when filtering, so the pixels come out upright —
    but if the display matrix also survives into the output, the player rotates
    the *already upright* picture a second time, which is how merged clips ended
    up on their side. ``-metadata:s:v:0 rotate=0`` clears it on the way out.

    Do **not** "fix" this with ``-display_rotation 0`` on the input: that does not
    mean "bake it in", it means *ignore* the source's rotation, so a phone video
    stays sideways. Measured: with that flag a 360x640 clip flagged 90° filled a
    720x1280 frame (i.e. was never rotated); with plain autorotation it became
    640x360 letterboxed, which is correct.

    **Fit and pad, never stretch.** ``scale=w:h`` alone squashes a 9:16 clip into
    a 16:9 frame. Letterboxing keeps every source's geometry, which matters as
    soon as one sequence mixes a saved post with a generated clip.
    """
    width, height = (int(part) for part in size.split("x"))
    video_filter = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
                    f"setsar=1,fps={FPS}")
    source_args = ["-i", source]      # autorotation is ffmpeg's default; keep it
    common = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS),
              "-metadata:s:v:0", "rotate=0",
              "-c:a", "aac", "-ar", SAMPLE_RATE, "-ac", CHANNELS, destination]
    if has_audio(source):
        _run([ffmpeg_exe(), "-y", *source_args, "-vf", video_filter, *common])
    else:
        _run([ffmpeg_exe(), "-y", *source_args,
              "-f", "lavfi", "-i",
              f"anullsrc=channel_layout=stereo:sample_rate={SAMPLE_RATE}",
              "-vf", video_filter, "-map", "0:v:0", "-map", "1:a:0", "-shortest",
              *common])


def ensure_faststart(mp4_bytes: bytes) -> bytes:
    """Move the MP4 ``moov`` atom to the front for progressive playback.

    A freshly-encoded MP4 (the video model's output, and ffmpeg's default) puts ``moov``
    *after* ``mdat``, so a browser must fetch the end of the file before it can
    play — over HTTP range requests that shows up as a ``<video>`` that starts,
    buffers, then stalls or stops part-way while the player keeps seeking back
    for metadata. ``-movflags +faststart`` re-muxes (``-c copy``, no re-encode,
    so it is cheap and lossless) with ``moov`` first.

    Best-effort: a file already faststart is rewritten identically, and any
    ffmpeg failure returns the input unchanged — a byte-for-byte-correct video
    that merely starts slowly beats no video at all. ``concat_clips`` already
    emits faststart for the multi-clip case; this covers the single clip that
    ``generate_video`` saves raw and the one-clip concat branch.
    """
    if not mp4_bytes:
        return mp4_bytes
    try:
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "in.mp4")
            output = os.path.join(directory, "out.mp4")
            with open(source, "wb") as handle:
                handle.write(mp4_bytes)
            _run([ffmpeg_exe(), "-y", "-i", source, "-c", "copy",
                  "-movflags", "+faststart", output])
            with open(output, "rb") as handle:
                return handle.read()
    except Exception as exc:  # noqa: BLE001 - never lose the video over this
        logger.warning("faststart remux failed, serving as-is: %s", exc)
        return mp4_bytes


def concat_clips(clips: list[bytes], size: str) -> bytes:
    """Normalize then concatenate clips into one MP4. Returns the merged bytes."""
    if not clips:
        raise ValueError("concat_clips: no clips provided")
    with tempfile.TemporaryDirectory() as directory:
        normalized = []
        for index, clip in enumerate(clips):
            source = os.path.join(directory, f"src{index}.mp4")
            destination = os.path.join(directory, f"norm{index}.mp4")
            with open(source, "wb") as handle:
                handle.write(clip)
            _normalize(source, destination, size)
            normalized.append(destination)

        if len(normalized) == 1:
            with open(normalized[0], "rb") as handle:
                return ensure_faststart(handle.read())

        listing = os.path.join(directory, "list.txt")
        with open(listing, "w") as handle:
            for path in normalized:
                handle.write(f"file '{path}'\n")
        merged = os.path.join(directory, "merged.mp4")
        _run([ffmpeg_exe(), "-y", "-f", "concat", "-safe", "0", "-i", listing,
              "-c", "copy", "-movflags", "+faststart", merged])
        with open(merged, "rb") as handle:
            data = handle.read()
    logger.info("Merged %d clip(s) into %d bytes at %s", len(clips), len(data), size)
    return data

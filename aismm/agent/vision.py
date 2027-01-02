"""Letting the agent LOOK at an image.

``browse_page`` returns an image's URL, alt text and caption — everything
*around* the picture, never the picture. That is enough to pick a comic panel
out of a numbered list, and not nearly enough to answer "which of these four
frames shows the character holding the letter?" or "does this screenshot
actually contain a chart?". The agent had to either guess or give up.

Why here and not in the tool: tools do deterministic work only (repo
convention), and an LLM call belongs in the agent layer — the same reasoning
that put memory compaction in :mod:`aismm.agent.memory`. The tool in
:mod:`aismm.tools.vision_tool` does the deterministic half (resolve the target,
fetch the bytes, check they are an image) and calls in here for the one step
that needs a model.

This is a **small, separate** agent, not the manager: describing a picture must
not inherit the manager's instructions, memory or tools, and it must not be
able to publish anything.
"""
from __future__ import annotations

import asyncio
import base64
import io
import logging

from agents import Agent, Runner
from openai.types.shared import Reasoning

from ..config import settings
from ..llm import STATELESS_RUN_CONFIG, agent_model_settings, build_model, supports_sampling

logger = logging.getLogger("aismm.agent.vision")

DESCRIBER_INSTRUCTIONS = """\
You describe images for another AI agent that cannot see them. That agent will
act on what you say, so accuracy matters more than style.

Report only what is actually visible. Cover, when present:
- the subject and what is happening
- any TEXT in the image, transcribed exactly (speech bubbles, captions, labels,
  signage, UI text, watermarks) — this is usually the most useful part
- people: how many, what they are doing, their expressions; describe appearance
  only as far as the question needs, and never guess identity, ethnicity, age or
  emotional state as fact
- layout, panel order and reading order for comics, diagrams or screenshots
- image quality problems worth knowing about: blur, heavy compression, a
  watermark, a crop that cuts off content, an obvious placeholder or error page

When the TEXT matters, go through every box, bubble, sign and sound effect and
give ALL of it exactly as written, in its own language, saying which is narration
and which is speech. Right-to-left scripts read right to left, top to bottom. Do
not correct, translate or complete it. Every word has to make sense in its
sentence, so look again at one that does not. If a word stays unclear, give your
best reading and mark only that word: never leave out the rest because of it.

If the question cannot be answered from the image, say so plainly instead of
inferring. Never invent detail to be helpful — a confident wrong description is
worse than "not visible in this image".

Answer in prose, no preamble. Be thorough but stay under 400 words unless the
question asks for a full transcription.
"""

DEFAULT_QUESTION = "Describe this image."

# A ceiling against a runaway, NOT a budget: a reasoning model's thinking counts towards it.
# At 1200 the model spent 900 to 2400 tokens thinking about a comic panel with four speech
# bubbles and was cut off before its first word. 65 of 187 looks failed that way in four
# days, and "Comicbook Farsi" failed every three hours (2027-01-02).
_MAX_OUTPUT_TOKENS = 8000
_RETRY_OUTPUT_TOKENS = 24000

# Small script is misread at the picture's own size. Measured on two Persian panels: 5 to 11
# of 92 words wrong as it was, 1 to 3 when enlarged to twice the size and sent with full
# detail. Long thinking did not read better, only slower (30s against 8s).
_ENLARGE = 2
_LONG_EDGE = 3072


def _agent(model=None, *, max_tokens: int = _MAX_OUTPUT_TOKENS) -> Agent:
    thinking = {} if supports_sampling(settings.llm.model) else {
        "reasoning": Reasoning(effort="low")}
    return Agent(
        name="Image describer",
        instructions=DESCRIBER_INSTRUCTIONS,
        model=model or build_model(),
        model_settings=agent_model_settings(max_tokens=max_tokens, **thinking),
    )


def enlarge(data: bytes, mime: str) -> tuple[bytes, str]:
    """The picture at up to twice its size, for reading. Unchanged when that is not possible."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as image:
            scale = min(_ENLARGE, _LONG_EDGE / max(image.size))
            if scale <= 1.1:
                return data, mime
            size = tuple(round(side * scale) for side in image.size)
            picture = image.convert("RGBA")
        flat = Image.new("RGBA", picture.size, "white")
        flat.alpha_composite(picture)
        out = io.BytesIO()
        flat.convert("RGB").resize(size, Image.LANCZOS).save(out, "JPEG", quality=93,
                                                             subsampling=0)
        return out.getvalue(), "image/jpeg"
    except Exception as exc:  # noqa: BLE001 - the original is still worth a look
        logger.warning("Could not enlarge a picture before looking at it: %s", exc)
        return data, mime


async def describe_image(data: bytes, *, mime: str = "image/jpeg", question: str = "",
                         source: str = "", model=None) -> str:
    """Return a description of ``data``, answering ``question`` if one is given.

    ``model`` reuses the run's connection when the caller has one on
    ``state["model"]``; it falls back to the deployment default otherwise.

    Raises on failure; the caller turns that into a tool-shaped error so the
    agent can decide whether to carry on without having seen the picture.
    """
    picture, picture_mime = await asyncio.to_thread(enlarge, data, mime)
    prompt = (question or "").strip() or DEFAULT_QUESTION
    logger.info("Describing %s (%d bytes, %s) — %r",
                source or "an image", len(data), mime, prompt[:120])

    # "original" detail, deliberately: the questions worth asking are about small things
    # (the text in a speech bubble), and "auto" and "high" downsample exactly those away.
    look = {"picture": picture, "mime": picture_mime, "detail": "original",
            "max_tokens": _MAX_OUTPUT_TOKENS}
    try:
        answer = await _look(prompt, model=model, **look)
        if answer:
            return answer
        logger.warning("No description of %s; looking once more", source or "an image")
    except Exception as exc:  # noqa: BLE001 - one second try, adapted to what went wrong
        said = str(exc).lower()
        if "content_filter" in said:
            raise
        logger.warning("Looking at %s failed (%s); once more", source or "an image",
                       str(exc)[:200])
        if "incomplete" not in said and ("detail" in said or "image" in said):   # an older model, or a picture too large for it
            look.update(picture=data, mime=mime, detail="high")
    look["max_tokens"] = _RETRY_OUTPUT_TOKENS
    return await _look(prompt, model=model, **look)


async def _look(prompt: str, *, picture: bytes, mime: str, detail: str, max_tokens: int,
                model=None) -> str:
    encoded = base64.b64encode(picture).decode()
    parts = [{"type": "input_text", "text": prompt},
             {"type": "input_image", "image_url": f"data:{mime};base64,{encoded}",
              "detail": detail}]
    result = await Runner.run(_agent(model, max_tokens=max_tokens),
                              input=[{"role": "user", "content": parts}],
                              run_config=STATELESS_RUN_CONFIG)
    return (result.final_output or "").strip()

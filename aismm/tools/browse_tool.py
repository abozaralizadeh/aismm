"""``browse_page`` / ``save_media`` — read real web pages and keep their media.

Playwright drives a headless Chromium, so JavaScript-rendered pages work — the
same engine SandBox/AIBlog uses (``AIBlog/tools/browseweb.py``), minus the
LangChain toolkit, since AISMM's tools are Agents-SDK ``@function_tool``s. It is
free and self-hosted; no API key, no per-call cost.

Two lessons carried over from AIBlog:

* **Tear the browser down inside the same event loop.** A Chromium subprocess
  finalized by GC later raises "Event loop is closed". The browser is cached on
  the run ``state`` and closed by ``manager_agent`` in a ``finally``.
* **Chromium binaries are a separate install** (``playwright install chromium``).
  Without them the factory returns ``None`` and the agent simply works without
  the tool, as with video when unconfigured.

...and one of our own: **headless Chromium announces itself in its User-Agent,
and that word alone gets the request refused.** See ``_browser_user_agent``.

Fetched media is written into the assets dir like generated media, so a browsed
image or video can be passed straight to ``publish``.

SSRF guard: the agent chooses the URL, so private, loopback and link-local
addresses are refused — on a cloud VM ``169.254.169.254`` would otherwise hand
the instance metadata (and its credentials) to the model.
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from urllib.parse import urljoin, urlparse

import httpx
from agents import function_tool

from ..assets import public_url, save_bytes
from .registry import register_tool

logger = logging.getLogger("aismm.tools.browse")

_NAV_TIMEOUT_MS = 45_000
_IDLE_TIMEOUT_MS = 15_000      # client-side rendering settle
_SELECTOR_TIMEOUT_MS = 20_000
# A modal's image is often fetched only once it is opened, and networkidle can
# report clear before the new <img> has even been given its src.
_CLICK_SETTLE_MS = 2_000
_TEXT_LIMIT = 12_000          # chars of page text returned to the model
_LINK_LIMIT = 60
_MEDIA_LIMIT = 40
_MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024

_IMAGE_TYPES = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/gif": "gif"}
_VIDEO_TYPES = {"video/mp4": "mp4", "video/quicktime": "mov", "video/webm": "webm"}

# Content types that carry no information about the payload — these are the only
# ones for which the URL's extension is worth guessing from.
_GENERIC_TYPES = {"application/octet-stream", "binary/octet-stream", "application/binary"}

# Pillow's name for a format -> our extension, for the sniffing fallback.
_PIL_FORMATS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif",
                "BMP": "bmp", "TIFF": "tiff"}


def sniff_media(data: bytes, content_type: str = "", url: str = "") -> tuple[str, str, str]:
    """Identify downloaded bytes as ``(kind, extension, how)``; ``("", "", why)`` if neither.

    **The bytes are the authority, not the Content-Type header.** Storage that
    was written without a content type serves ``application/octet-stream`` — the
    Azure blob behind this project's own comic panels does exactly that — and a
    perfectly good PNG then looks like a binary blob. Trusting the header meant
    refusing real media.

    Order: magic numbers, then Pillow (covers formats we have no magic for),
    then the declared Content-Type, and finally the URL's extension as a hint of
    last resort.
    """
    head = data[:16]

    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image", "png", "magic:png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image", "jpg", "magic:jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image", "gif", "magic:gif"
    if head[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image", "webp", "magic:webp"
    if data[4:8] == b"ftyp":
        brand = data[8:12]
        return "video", ("mov" if brand[:2] == b"qt" else "mp4"), "magic:isobmff"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video", "webm", "magic:matroska"

    try:
        from io import BytesIO

        from PIL import Image

        with Image.open(BytesIO(data)) as image:
            ext = _PIL_FORMATS.get((image.format or "").upper())
            if ext:
                return "image", ext, f"pillow:{image.format}"
    except Exception:  # noqa: BLE001 - not an image Pillow understands
        pass

    declared = (content_type or "").split(";")[0].strip().lower()
    if declared in _IMAGE_TYPES:
        return "image", _IMAGE_TYPES[declared], f"content-type:{declared}"
    if declared in _VIDEO_TYPES:
        return "video", _VIDEO_TYPES[declared], f"content-type:{declared}"

    # A server that positively declares something non-media (an HTML error page,
    # a PDF) is believed — otherwise a 404 page served at ".../panel.jpg" would
    # be saved as a broken image. Only a generic/absent type falls through to the
    # URL extension.
    if declared and declared not in _GENERIC_TYPES:
        return "", "", f"served as {declared}, which is not an image or video"

    ext = (url or "").split("?")[0].rsplit(".", 1)[-1].lower() if "." in (url or "") else ""
    if ext in {"jpg", "jpeg", "png", "webp", "gif"}:
        return "image", ("jpg" if ext == "jpeg" else ext), f"url-extension:{ext}"
    if ext in {"mp4", "mov", "webm"}:
        return "video", ext, f"url-extension:{ext}"

    return "", "", (f"could not identify the bytes as an image or video "
                    f"(content-type {declared or 'absent'}, {len(data)} bytes)")


def playwright_available() -> bool:
    try:
        import playwright.async_api  # noqa: F401
    except ImportError:
        return False
    return True


# --- URL safety --------------------------------------------------------------- #

def is_public_url(url: str) -> tuple[bool, str]:
    """Reject anything that isn't a public http(s) address (SSRF guard)."""
    parsed = urlparse(url or "")
    if parsed.scheme not in {"http", "https"}:
        return False, "Only http(s) URLs are allowed."
    host = parsed.hostname
    if not host:
        return False, "URL has no host."
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        return False, f"Could not resolve host: {exc}"
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            continue
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            return False, f"Refusing to browse a non-public address ({ip})."
    return True, ""


# --- browser lifecycle -------------------------------------------------------- #

def _lock(state: dict, key: str) -> asyncio.Lock:
    """The per-run lock for one lifecycle slot.

    ``setdefault`` is a single dict operation with no ``await`` inside it, so
    creating the lock cannot itself race the way the thing it guards did.
    Browser and context get SEPARATE locks: ``asyncio.Lock`` is not reentrant,
    and ``get_context`` needs a browser.
    """
    return state.setdefault(key, asyncio.Lock())


async def get_browser(state: dict):
    """Lazily launch ONE Chromium per run and cache it on ``state``.

    The check and the act must be under a lock. This was
    ``if state.get("_browser") is None:`` followed by two ``await``s before the
    assignment — and the Agents SDK issues tool calls in PARALLEL, so a turn that
    browsed ten pages at once had ten coroutines all see ``None``, all launch a
    Chromium, and all but the last write get thrown away. Measured on one live
    run: eight "Playwright Chromium started" lines inside two seconds.

    The orphans are not merely wasteful. ``close_browser`` can only close the one
    browser ``state`` remembers, so the rest are finalized by the garbage
    collector after the loop has gone — which is the
    ``RuntimeError: Event loop is closed`` traceback storm at the end of the run,
    one per leaked browser. Earlier this starved the VM badly enough that a
    Chromium launch took 484s and runs died with ``Target crashed``.
    """
    if state.get("_browser") is not None:      # fast path: no lock once it exists
        return state["_browser"]
    async with _lock(state, "_browser_lock"):
        # RE-CHECK under the lock — whoever waited here while another coroutine
        # launched must use that browser, not start a second one.
        if state.get("_browser") is None:
            from playwright.async_api import async_playwright

            playwright = await async_playwright().start()
            browser = await playwright.chromium.launch(
                headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
            state["_playwright"] = playwright
            state["_browser"] = browser
            logger.info("Playwright Chromium started")
    return state["_browser"]


async def _browser_user_agent(browser) -> str:
    """The browser's own User-Agent with ``HeadlessChrome`` renamed to ``Chrome``.

    That one word is the whole reason Medium was unreachable. Every browse of a
    Medium URL came back as Cloudflare's ``403 "Sorry, you have been blocked"``
    page, and the agent — correctly — reported the link as blocked. Measured on
    one article, same code either side:

    ==========================================  ======  =======================
    context                                     status  page text
    ==========================================  ======  =======================
    default (``…HeadlessChrome/149…``)             403  687 chars of challenge
    same, UA with ``Headless`` dropped             200  15,484 chars of article
    ==========================================  ======  =======================

    Hiding ``navigator.webdriver`` and launching with
    ``--disable-blink-features=AutomationControlled`` on top changed **nothing**
    (200 either way), so neither is carried here — this is a string match on the
    header, not a fingerprinting arms race.

    The version is read off the running browser instead of pinning a UA string,
    because Chromium *also* sends its real version in the ``sec-ch-ua`` client
    hints: a UA claiming a different Chrome to the one making the request is a
    mismatch a bot check can act on, and a pinned string rots at every upgrade.
    """
    context = await browser.new_context()
    try:
        page = await context.new_page()
        ua = await page.evaluate("() => navigator.userAgent")
    finally:
        await context.close()
    return (ua or "").replace("HeadlessChrome", "Chrome")


async def get_context(state: dict):
    """One browser context per run, presenting as an ordinary desktop Chrome.

    Locked for the same reason as :func:`get_browser`, and the same live run
    showed it: seven "Browser context ready" lines. A second context is worse
    than a second browser here — ``_drop_clearance_cookie`` works per context, so
    parallel browses landing in different contexts defeat the Cloudflare fix too.

    ``get_browser`` is awaited OUTSIDE this lock: it takes its own, and
    ``asyncio.Lock`` is not reentrant.
    """
    if state.get("_context") is not None:
        return state["_context"]
    browser = await get_browser(state)
    async with _lock(state, "_context_lock"):
        if state.get("_context") is None:
            options = {}
            try:
                user_agent = await _browser_user_agent(browser)
                if user_agent:
                    options["user_agent"] = user_agent
            except Exception as exc:  # noqa: BLE001 - a plain context still browses
                logger.warning("Could not read the browser User-Agent (%s); "
                               "sites that refuse headless browsers may block this run", exc)
            state["_context"] = await browser.new_context(**options)
            logger.info("Browser context ready (ua=%s)", options.get("user_agent", "default"))
    return state["_context"]


# Cloudflare's clearance token. It is bound to the client that was issued it, so
# handing it back from a headless browser is worse than never having had one:
# measured over six Medium URLs in one context, the first two loaded and every
# request after them was refused instantly (0.2s, 403, "you have been blocked")
# — a run that browses one Medium page then a second was blocked on the second.
# Dropping this one cookie before each navigation made it 6/6. Clearing
# `__cf_bm` instead changed nothing, so it is specifically the clearance token.
_CLEARANCE_COOKIE = "cf_clearance"


async def _drop_clearance_cookie(context) -> None:
    try:
        await context.clear_cookies(name=_CLEARANCE_COOKIE)
    except Exception as exc:  # noqa: BLE001 - never fail a browse over a cookie
        logger.debug("Could not clear %s: %s", _CLEARANCE_COOKIE, exc)


async def close_browser(state: dict) -> None:
    """Close the run's browser. Call from a ``finally`` in the same event loop."""
    state.pop("_context", None)          # closed with the browser below
    state.pop("_browser_lock", None)
    state.pop("_context_lock", None)
    browser, playwright = state.pop("_browser", None), state.pop("_playwright", None)
    try:
        if browser is not None:
            await browser.close()
    except Exception as exc:  # noqa: BLE001 - teardown must not mask a run error
        logger.warning("Browser close failed: %s", exc)
    finally:
        try:
            if playwright is not None:
                await playwright.stop()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Playwright stop failed: %s", exc)


# --- tools --------------------------------------------------------------------- #

# Collects every image on the page with the context an agent needs to pick the
# right one: its alt text ("Panel 1"), its real dimensions, the full-resolution
# source hiding in data-full/data-src/srcset, and the text of the block it sits
# in (a comic panel's dialogue, a figure's caption).
_EXTRACT_IMAGES_JS = """
() => {
  // An <img src=""> reports the PAGE's url as img.src, so a modal image that has
  // not been opened yet used to be listed as an image of the page itself.
  const own = (img) => img.currentSrc || (img.getAttribute('src') ? img.src : '');
  const best = (img) => {
    // A thumbnail in src often has the full asset in a data attribute or srcset.
    for (const attr of ['data-full', 'data-src', 'data-original', 'data-lazy-src']) {
      const v = img.getAttribute(attr);
      if (v) return v;
    }
    if (img.srcset) {
      const last = img.srcset.split(',').pop().trim().split(/\\s+/)[0];
      if (last) return last;
    }
    return own(img);
  };
  const caption = (img) => {
    const fig = img.closest('figure');
    if (fig && fig.innerText.trim()) return fig.innerText.trim();
    let node = img.parentElement;
    for (let i = 0; i < 4 && node; i++) {
      const t = (node.innerText || '').trim();
      if (t.length > 20) return t;
      node = node.parentElement;
    }
    return '';
  };
  return [...document.images].map(img => ({
    src: own(img),
    full: best(img),
    alt: (img.alt || img.title || img.getAttribute('aria-label') || '').trim(),
    id: img.id || '',
    before: img.dataset.aismmBefore === undefined ? null : img.dataset.aismmBefore,
    width: img.naturalWidth,
    height: img.naturalHeight,
    caption: caption(img).slice(0, 600),
  }));
}
"""

# Force lazy images to load, then scroll so viewport-triggered ones fire too.
_LOAD_IMAGES_JS = """
async () => {
  document.querySelectorAll('img[loading="lazy"]').forEach(i => { i.loading = 'eager'; });
  for (let y = 0; y < document.body.scrollHeight; y += 600) {
    window.scrollTo(0, y);
    await new Promise(r => setTimeout(r, 100));
  }
  window.scrollTo(0, 0);
  await Promise.all([...document.images]
    .filter(i => !i.complete)
    .map(i => new Promise(res => { i.onload = i.onerror = res; setTimeout(res, 3000); })));
}
"""


# A bot wall is a *successful* page load — the tool returned a title, some text
# and a 200-shaped result — so without this check the agent is handed
# "Sorry, you have been blocked" as if it were the article, and there is nothing
# in the result to say otherwise. Same rule as `list_dms` raising rather than
# returning []: a refusal must not be able to look like content.
_WALL_PHRASES = (
    "you have been blocked",
    "attention required",
    "just a moment",
    "checking your browser before accessing",
    "verify you are human",
    "enable javascript and cookies to continue",
    "access denied",
)
# Challenge pages are tiny; a real article is not. The length test is what keeps
# an article *about* Cloudflare from being mistaken for one of its blocks.
_WALL_MAX_CHARS = 2_000


def _bot_wall(status: int | None, title: str, text: str) -> str:
    """Name the wall this page is, or ``""`` if it looks like real content."""
    if len(text or "") > _WALL_MAX_CHARS:
        return ""
    blob = f"{title or ''}\n{text or ''}".lower()
    for phrase in _WALL_PHRASES:
        if phrase in blob:
            return phrase
    if status in (401, 403, 429):
        return f"HTTP {status}"
    return ""


# Run just before a click: remember what every image showed, so the result can say
# which images the click REVEALED. A character sheet in a modal has no alt text and
# no caption, and in a list of fifteen panels nothing else told the agent that the
# picture it had clicked for was right there (run fd2a9eb0 failed saying so).
_MARK_IMAGES_JS = """
() => { for (const img of document.images) {
  img.dataset.aismmBefore = img.currentSrc || (img.getAttribute('src') ? img.src : '');
} }
"""


async def _control_label(page, selector: str) -> str:
    """The words on the control about to be clicked ("View character reference sheet")."""
    try:
        label = await page.eval_on_selector(
            selector, "e => (e.getAttribute('title') || e.getAttribute('aria-label')"
                      " || e.innerText || '').trim()")
    except Exception:  # noqa: BLE001 - a label is a nicety, never a reason to fail
        return ""
    return (label or "")[:80]


def _revealed(image: dict) -> bool:
    """Did this image appear, or change picture, because of the click?"""
    before = image.get("before")
    return before is None or before != (image.get("src") or "")


def _is_decorative(image: dict) -> bool:
    """Drop favicons, tracking pixels and spacers — never what the agent wants."""
    src = (image.get("src") or "").lower()
    if not src:
        return True
    if "favicon" in src or "/static/icon" in src:
        return True
    width, height = image.get("width") or 0, image.get("height") or 0
    return bool(width and height and (width < 64 or height < 64))


async def perform_browse_page(state: dict, url: str, scroll: bool = True,
                              wait_for: str = "", click: str = "") -> dict:
    """Render one page and extract text/links/media (extracted for testability).

    Waiting is the hard part: many pages render their real content from
    JavaScript *after* DOMContentLoaded, so extracting too early returns the
    loading skeleton ("Generating…") and none of the images. We therefore wait
    for the network to go idle, optionally for a caller-supplied selector, and
    then force lazy images to load before reading the DOM.

    ``click`` handles the other half: content that does not exist until something
    is pressed. A comic page kept its character sheet in a modal whose ``<img>``
    carried **no src at all** until a button set it — invisible to any amount of
    waiting, and the button was a ``<button>`` so it wasn't in ``links`` either.
    Clicking first, then extracting, is the only way to reach that.

    ``buttons`` is returned for the same reason: without it the agent cannot even
    discover that such a control exists.
    """
    ok, why = is_public_url(url)
    if not ok:
        return {"error": "url_not_allowed", "message": why}
    try:
        context = await get_context(state)
        await _drop_clearance_cookie(context)
        page = await context.new_page()
        try:
            response = await page.goto(url, timeout=_NAV_TIMEOUT_MS,
                                       wait_until="domcontentloaded")
            status = getattr(response, "status", None)
            # Let client-side rendering finish. networkidle is best-effort: a page
            # with polling/analytics never reaches it, so a timeout is not fatal.
            try:
                await page.wait_for_load_state("networkidle", timeout=_IDLE_TIMEOUT_MS)
            except Exception:  # noqa: BLE001
                logger.debug("networkidle not reached for %s; continuing", url)
            if wait_for:
                try:
                    await page.wait_for_selector(wait_for, timeout=_SELECTOR_TIMEOUT_MS)
                except Exception:  # noqa: BLE001
                    logger.info("wait_for selector %r never appeared on %s", wait_for, url)
            clicked, click_label = "", ""
            if click:
                try:
                    await page.evaluate(_MARK_IMAGES_JS)
                    click_label = await _control_label(page, click)
                    await page.click(click, timeout=_SELECTOR_TIMEOUT_MS)
                    clicked = click
                    # Whatever the click opened has to fetch and paint before we
                    # read the DOM — a modal image typically has no src until now.
                    try:
                        await page.wait_for_load_state("networkidle",
                                                       timeout=_IDLE_TIMEOUT_MS)
                    except Exception:  # noqa: BLE001
                        pass
                    await page.wait_for_timeout(_CLICK_SETTLE_MS)
                    logger.info("Clicked %r on %s before reading", click, url)
                except Exception as exc:  # noqa: BLE001 - report, keep the page
                    logger.info("click selector %r did not work on %s: %s", click, url, exc)

            if scroll:
                await page.evaluate(_LOAD_IMAGES_JS)
                # One more settle: scrolling usually triggers further fetches.
                try:
                    await page.wait_for_load_state("networkidle", timeout=_IDLE_TIMEOUT_MS)
                except Exception:  # noqa: BLE001
                    pass

            title = await page.title()
            text = await page.evaluate(
                "() => (document.querySelector('article, main') || document.body).innerText")
            links = await page.eval_on_selector_all(
                "a[href]", "els => els.map(e => ({text: e.innerText.trim().slice(0, 120),"
                           " href: e.href})).filter(l => l.href.startsWith('http'))")
            # Clickable controls that are NOT links, so the agent can discover a
            # modal/tab/accordion it would otherwise never know about. Selectors
            # are handed back ready to pass straight to `click`.
            buttons = await page.eval_on_selector_all(
                "button, [role=button], summary",
                "els => els.map(e => ({"
                "  label: (e.innerText || e.getAttribute('aria-label') || '').trim().slice(0, 60),"
                "  selector: e.id ? '#' + e.id"
                "    : (e.getAttribute('aria-label') ? '[aria-label=\"' +"
                "        e.getAttribute('aria-label') + '\"]' : '')"
                "})).filter(b => b.label && b.selector)")
            images = await page.evaluate(_EXTRACT_IMAGES_JS)
            videos = await page.eval_on_selector_all(
                "video, video source",
                "els => els.map(e => e.currentSrc || e.src).filter(Boolean)")
        finally:
            await page.close()
    except Exception as exc:  # noqa: BLE001 - report, don't kill the run
        logger.warning("browse_page failed for %s: %s", url, exc)
        return {"error": "browse_failed", "message": f"{type(exc).__name__}: {exc}"}

    text = (text or "").strip()
    wall = _bot_wall(status, title, text)
    if wall:
        logger.warning("browse_page was refused by %s (%s, HTTP %s)", url, wall, status)
        return {
            "error": "blocked",
            "message": (
                f"{url} refused an automated browser ({wall}). What came back is the "
                f"block page, not the content — do NOT quote or summarise it. The "
                f"browser already presents itself as an ordinary desktop Chrome, so "
                f"asking again for the same URL will get the same wall. Use another "
                f"source for this material, or a different URL for the same story "
                f"(a syndicated copy, the author's own site, the publication's RSS)."),
            "status": status,
            "title": title,
        }
    truncated = len(text) > _TEXT_LIMIT

    kept, seen = [], set()
    for image in images or []:
        if _is_decorative(image):
            continue
        absolute = urljoin(url, image.get("full") or image.get("src") or "")
        if not absolute or absolute in seen:
            continue
        seen.add(absolute)
        item = {
            "url": absolute,
            "alt": image.get("alt", ""),
            "width": image.get("width") or 0,
            "height": image.get("height") or 0,
            "caption": (image.get("caption") or "").strip(),
        }
        if image.get("id"):
            item["element_id"] = image["id"]
        if not item["width"] and not item["height"] and absolute != url:
            # Loading was forced and waited for, so a 0x0 image with an address is
            # one the browser could not load: a dead link, not a slow one.
            item["broken"] = True
        if clicked and _revealed(image):
            item["revealed_by_click"] = (f"{clicked} ({click_label})" if click_label
                                         else clicked)
        kept.append(item)
    # What the click opened is what the agent clicked for, so it goes first, and it
    # is never the image that falls off the end of the list.
    kept.sort(key=lambda i: "revealed_by_click" not in i)
    kept = kept[:_MEDIA_LIMIT]

    video_urls, seen_videos = [], set()
    for item in videos or []:
        absolute = urljoin(url, item)
        if absolute not in seen_videos:
            seen_videos.add(absolute)
            video_urls.append(absolute)
        if len(video_urls) >= _MEDIA_LIMIT:
            break

    controls, seen_selectors = [], set()
    for button in buttons or []:
        selector = button.get("selector", "")
        if selector and selector not in seen_selectors:
            seen_selectors.add(selector)
            controls.append(button)
        if len(controls) >= _LINK_LIMIT:
            break

    revealed = sum("revealed_by_click" in i for i in kept)
    logger.info("browse_page %s -> %d chars, %d image(s), %d link(s), %d button(s)%s",
                url, len(text), len(kept), len(links or []), len(controls),
                f", clicked {clicked!r} (revealed {revealed} image(s))" if clicked else "")
    result = {
        "url": url,
        "title": title,
        "text": text[:_TEXT_LIMIT],
        "text_truncated": truncated,
        "links": [{"text": l["text"], "href": l["href"]} for l in (links or [])[:_LINK_LIMIT]],
        "buttons": controls,
        "images": kept,
        "videos": video_urls,
    }
    broken = [i.get("alt") or i["url"] for i in kept if i.get("broken")]
    if broken:
        result["broken_images"] = (
            f"The browser could not load {len(broken)} image(s) on this page: "
            f"{', '.join(broken[:10])}. save_media will tell you whether each is really "
            f"gone (missing_at_source) or just failed this time.")
    if click:
        result["clicked"] = clicked
        if clicked and not any("revealed_by_click" in i for i in kept):
            result["click_note"] = (
                "The click worked but no new image appeared. If you expected one, call "
                "again with wait_for set to that image's selector.")
        if not clicked:
            result["click_failed"] = (
                f"Nothing matched {click!r}, so the page was read unchanged. Check the "
                f"`buttons` list for a selector that exists.")
    return result


def _make_browse_page(state: dict):
    if not playwright_available():
        return None

    @function_tool
    async def browse_page(url: str, scroll: bool = True, wait_for: str = "",
                          click: str = "") -> dict:
        """Open a web page in a real browser and read it.

        Runs JavaScript, so it works on pages that a plain HTTP fetch returns
        empty. Returns the page title, its visible text, its links, its clickable
        ``buttons``, and its media. Each image comes back as
        ``{url, alt, width, height, caption}`` — ``alt`` often identifies it
        ("Panel 1"), ``caption`` is the text of the block around it (a comic
        panel's dialogue, a figure's caption), and ``url`` is the FULL-resolution
        source when the page exposes one. Pass that ``url`` to ``save_media`` to
        download it for posting. Decorative images (favicons, tracking pixels,
        anything under 64px) are filtered out.

        **If something you were told exists is not in the result, look at
        ``buttons``.** Content behind a modal, tab or accordion may not be in the
        page at all until its control is pressed — an image can sit there with no
        ``src`` whatsoever — and no amount of waiting will reveal it. Call again
        with ``click`` set to that button's ``selector``. Buttons are not links,
        so they never appear under ``links``.

        Args:
            url: Absolute http(s) URL to open.
            scroll: Scroll to the bottom first so lazy-loaded images and
                infinite-scroll items are present. Leave true for feeds and
                article lists.
            wait_for: Optional CSS selector to wait for before reading the page.
                Use it when the content is drawn by JavaScript and the first
                attempt came back with a placeholder ("Loading…", "Generating…")
                or no images — e.g. "img[alt^=Panel]" or ".comic-panels img".
            click: Optional CSS selector to CLICK before reading, for content that
                only exists once opened — e.g. "#charSheetLink" to open a
                character-sheet modal. Take the selector from ``buttons``. The
                result reports ``clicked``, or ``click_failed`` if nothing matched.
                Images the click opened come FIRST in ``images`` and carry
                ``revealed_by_click`` (the control and its label): that is the
                picture you clicked for, even when it has no alt text or caption.
        """
        return await perform_browse_page(state, url, scroll, wait_for, click)

    return browse_page


# A 404 or 410 that is still there on the second try is an answer, not a hiccup.
_GONE_STATUSES = (404, 410)
_GONE_ATTEMPTS = 2
_GONE_PAUSE_SECONDS = 2.0

MISSING_ADVICE = (
    "This file does not exist at its source: the address answered {status} on {attempts} "
    "tries, so the next run will get the same answer. Do not wait for it and do not "
    "fail the run over it. Post the items that DO exist, keeping the brief's and the "
    "operator note's rules for grouping and text. Include this item's text (its "
    "dialogue, caption or description) in the post where the item would have been, so "
    "the story stays whole. Then record in memory that it was missing at the source and "
    "skipped, and move your position past it.")


async def perform_save_media(state: dict, url: str) -> dict:
    """Download one image/video into the assets dir (extracted for testability)."""
    ok, why = is_public_url(url)
    if not ok:
        return {"error": "url_not_allowed", "message": why}
    status = None
    for attempt in range(1, _GONE_ATTEMPTS + 1):
        try:
            async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
                resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0 (AISMM)"})
                status = resp.status_code
                if status in _GONE_STATUSES and attempt < _GONE_ATTEMPTS:
                    await asyncio.sleep(_GONE_PAUSE_SECONDS)
                    continue
                if status in _GONE_STATUSES:
                    break
                resp.raise_for_status()
                content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                data = resp.content
                break
        except Exception as exc:  # noqa: BLE001
            logger.warning("save_media failed for %s: %s", url, exc)
            return {"error": "download_failed", "message": f"{type(exc).__name__}: {exc}"}
    if status in _GONE_STATUSES:
        # Recorded in CODE: the memory guard lets a position move past an item that
        # is gone for good, and report_failure asks once before giving up over it.
        state.setdefault("missing_at_source", []).append(url)
        logger.warning("save_media: %s answered %s on %d tries, missing at source",
                       url, status, _GONE_ATTEMPTS)
        return {"error": "missing_at_source", "permanent": True, "status": status,
                "url": url,
                "message": MISSING_ADVICE.format(status=status, attempts=_GONE_ATTEMPTS)}

    kind, ext, how = sniff_media(data, content_type, url)
    if not kind:
        logger.warning("save_media could not identify %s: %s", url, how)
        return {"error": "unsupported_media",
                "message": f"{url} is not an image or video — {how}."}
    if len(data) > _MAX_DOWNLOAD_BYTES:
        return {"error": "too_large",
                "message": f"{len(data)} bytes exceeds the {_MAX_DOWNLOAD_BYTES} byte limit."}

    path = save_bytes(data, ext)
    asset = {"path": path, "kind": kind, "public_url": public_url(path),
             "source_url": url, "bytes": len(data)}
    state.setdefault("assets", []).append(asset)
    logger.info("Saved %s (.%s via %s, %d bytes) from %s", kind, ext, how, len(data), url)
    return {"asset_path": path, "kind": kind, "public_url": asset["public_url"],
            "bytes": len(data), "source_url": url}


def _make_save_media(state: dict):
    if not playwright_available():
        return None

    @function_tool
    async def save_media(url: str) -> dict:
        """Download an image or video found on a page so it can be posted.

        Use with an image/video URL returned by ``browse_page``. The file is
        stored alongside generated media; pass the returned ``asset_path`` to
        ``publish``.

        Only real image/video responses are kept — an HTML page or a PDF is
        rejected rather than saved as a broken asset.

        ``error="missing_at_source"`` means the file is gone at its source (404 or
        410 on repeated tries), not that this attempt failed. Do not wait for it:
        post what exists, carry the missing item's text, and move on. The
        ``message`` says how.
        """
        return await perform_save_media(state, url)

    return save_media


register_tool("browse_page", _make_browse_page)
register_tool("save_media", _make_save_media)

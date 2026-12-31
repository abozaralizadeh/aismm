"""Smoke test: make one short video clip and save it under data/assets/.

    python scripts/smoke_video.py            # generate a clip
    python scripts/smoke_video.py --pool     # just print the resource pool, no API calls
    python scripts/smoke_video.py --check    # ask each resource whether it can serve
                                            # the model at all: no job, nothing billed

Skips gracefully (exit 0) if no video resource is configured.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without `pip install -e .`

from aismm.assets import save_bytes  # noqa: E402
from aismm.tools import video_config
from aismm.tools.clip_prompt import build_clip_prompt
from aismm.tools.video_client import ClipRequest, check_pool, create_clip_with_failover


def _host(endpoint: str) -> str:
    return endpoint.split("://", 1)[-1].split("/", 1)[0]


def print_pool() -> None:
    """Show how the comma-separated endpoints/keys got aligned into resources."""
    pool = video_config.pool()
    print(f"video pool: {len(pool)} resource(s), up to {video_config.max_attempts()} tried per clip")
    for i, r in enumerate(pool):
        key = r["key"]
        masked = f"{key[:4]}…{key[-2:]} ({len(key)} chars)" if key else "MISSING"
        print(f"  [{i}] {_host(r['endpoint']):45} model={r['model']:10} key={masked}")


async def check() -> int:
    """Report which resources can actually serve the model. Returns an exit code.

    A pool member with a valid key and no such deployment is invisible until a
    run spends a whole generation on it and fails — which is how video
    generation stayed broken for three days while the pool "load balanced"
    between a rejected key and a resource that had never had the model on it.
    """
    print("\nChecking each resource (no job is created, nothing is billed)…")
    results = await check_pool()
    for r in results:
        print(f"  {'OK  ' if r['ok'] else 'FAIL'} {r['host']:45} {r['detail']}")
    healthy = sum(1 for r in results if r["ok"])
    print(f"\n{healthy} of {len(results)} resource(s) can serve the video model.")
    if not healthy:
        print("No resource can generate video — every run that needs a clip will fail.")
    return 0 if healthy else 1


async def main() -> None:
    if not video_config.enabled():
        print("Video not configured (AZURE_VIDEO_ENDPOINTS / AZURE_VIDEO_KEYS unset), skipping.")
        return
    print_pool()
    if "--check" in sys.argv:
        sys.exit(await check())
    if "--pool" in sys.argv:
        return
    print("\nRequesting a 4s portrait clip…")
    mp4, resource = await create_clip_with_failover(ClipRequest(
        build_clip_prompt("A calm sunrise over a quiet ocean, wide static shot, soft warm light."),
        seconds=4))
    path = save_bytes(mp4, "mp4")
    print(f"Served by {_host(resource['endpoint'])}")
    print(f"Saved {len(mp4):,} bytes -> {path}")


if __name__ == "__main__":
    asyncio.run(main())

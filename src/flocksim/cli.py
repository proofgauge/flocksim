"""Command-line interface for flocksim."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from flocksim import __version__
from flocksim.media import IMAGE_EXTS, VIDEO_EXTS, save_image, write_clip
from flocksim.presets import PRESETS, list_presets
from flocksim.render import render_clip, simulate_frames


def _res(text: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("resolution must look like 1280x720") from None
    return w, h


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="flocksim",
        description="Procedural animal and wildlife collective motion: boids with articulated bodies.",
    )
    p.add_argument("--version", action="version", version=f"flocksim {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="render a preset to PNG, GIF or MP4")
    r.add_argument("-p", "--preset", default="starling-murmuration", choices=list_presets())
    r.add_argument("-o", "--output", default="flocksim.mp4", help="output path (.png .jpg .gif .mp4)")
    r.add_argument("--seed", type=int, default=3)
    r.add_argument("--count", type=int, default=None, help="number of creatures")
    r.add_argument("--cohesion", type=float, default=None, help="override cohesion weight")
    r.add_argument("--alignment", type=float, default=None, help="override alignment weight")
    r.add_argument("--speed", type=float, default=None, help="speed multiplier (1.0 = preset)")
    r.add_argument("--duration", type=float, default=4.0, help="clip length in seconds")
    r.add_argument("--fps", type=int, default=30)
    r.add_argument("--resolution", type=_res, default=None, help="WIDTHxHEIGHT, e.g. 1280x720")
    r.add_argument("--width", type=int, default=None)
    r.add_argument("--height", type=int, default=None)
    r.add_argument("--frame", type=int, default=40, help="for PNG: which frame after warm-up to save")
    r.add_argument("--loop", action="store_true", help="crossfade the clip ends into a seamless loop")
    r.add_argument("--supersample", type=int, default=2, choices=(1, 2, 3),
                   help="antialiasing factor (1 = faster)")

    s = sub.add_parser("sheet", help="render the 3x2 six-preset wildlife proof sheet")
    s.add_argument("-o", "--output", default="proof-sheet.png")
    s.add_argument("--panel-width", type=int, default=560)
    s.add_argument("--seed", type=int, default=3)

    st = sub.add_parser("studio", help="launch the local dark-mode web studio")
    st.add_argument("--host", default="127.0.0.1")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--no-browser", action="store_true")

    sub.add_parser("presets", help="list the six wildlife presets")
    return p


def _size(ns: argparse.Namespace) -> tuple[int, int]:
    w, h = ns.resolution if ns.resolution else (1280, 720)
    if ns.width is not None:
        w = ns.width
    if ns.height is not None:
        h = ns.height
    if not (32 <= w <= 4096 and 32 <= h <= 4096):
        raise ValueError("width and height must be between 32 and 4096")
    return w, h


def cmd_render(ns: argparse.Namespace) -> int:
    out = Path(ns.output)
    ext = out.suffix.lower()
    if ext not in IMAGE_EXTS | VIDEO_EXTS:
        raise ValueError(f"unsupported output type '{ext}'; use .png, .jpg, .gif or .mp4")
    w, h = _size(ns)
    if ns.fps <= 0:
        raise ValueError("fps must be positive")
    kw = dict(count=ns.count, cohesion=ns.cohesion, alignment=ns.alignment, speed=ns.speed,
              ss=ns.supersample)
    if ext in IMAGE_EXTS:
        frame = list(simulate_frames(ns.preset, w, h, ns.seed, max(1, ns.frame), fps=ns.fps,
                                     **kw))[-1]
        save_image(frame, out)
        print(f"wrote {out} ({w}x{h}, {ns.preset})")
        return 0
    if ns.duration <= 0:
        raise ValueError("duration must be positive")
    n = max(2, int(round(ns.duration * ns.fps)))
    frames = render_clip(ns.preset, w, h, ns.seed, n, fps=ns.fps, loop=ns.loop, **kw)
    count = write_clip(frames, out, ns.fps)
    print(f"wrote {out} ({count} frames, {ns.preset})")
    return 0


def cmd_sheet(ns: argparse.Namespace) -> int:
    from flocksim.sheet import proof_sheet

    sheet = proof_sheet(panel_w=ns.panel_width, seed=ns.seed)
    save_image(np.asarray(sheet.convert("RGB")), ns.output)
    print(f"wrote {ns.output} ({sheet.width}x{sheet.height})")
    return 0


def cmd_presets() -> int:
    for slug in list_presets():
        p = PRESETS[slug]
        print(f"{slug:<22} {p.name:<20} {p.tagline}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    try:
        if ns.cmd == "render":
            return cmd_render(ns)
        if ns.cmd == "sheet":
            return cmd_sheet(ns)
        if ns.cmd == "presets":
            return cmd_presets()
        if ns.cmd == "studio":
            from flocksim.studio import serve

            serve(ns.host, ns.port, open_browser=not ns.no_browser)
            return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

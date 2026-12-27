"""Frame export: PNG stills, palette-optimised GIF loops and H.264 MP4 via FFmpeg."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path

import numpy as np
from PIL import GifImagePlugin, Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".gif", ".mp4"}


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg was not found on PATH; it is required for MP4 output")
    return exe


def _rgb(arr: np.ndarray) -> np.ndarray:
    if (not isinstance(arr, np.ndarray) or np.ma.isMaskedArray(arr) or arr.dtype != np.uint8
            or arr.ndim != 3 or arr.shape[2] != 3 or not arr.size):
        raise ValueError("expected a nonempty H×W×3 RGB uint8 frame")
    return arr


def save_image(arr: np.ndarray, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(_rgb(arr))
    if p.suffix.lower() not in IMAGE_EXTS or p.is_symlink() or (p.exists() and not p.is_file()):
        raise ValueError("unsupported image destination")
    with tempfile.TemporaryDirectory(dir=p.parent, prefix=".flocksim-") as tmp:
        staged = Path(tmp) / ("still" + p.suffix)
        if p.suffix.lower() in (".jpg", ".jpeg"):
            img.save(staged, quality=95, subsampling=0)
        else:
            img.save(staged)
        staged.replace(p)


class ClipWriter:
    """Pipe RGB frames into FFmpeg (MP4) or collect them for a high-quality GIF."""

    def __init__(self, path: str | Path, width: int, height: int, fps: float, crf: int = 15):
        self.path = Path(path)
        if (self.path.suffix.lower() not in VIDEO_EXTS or self.path.is_symlink()
                or (self.path.exists() and not self.path.is_file())):
            raise ValueError("expected a GIF or MP4 destination")
        if not np.isfinite(fps) or not 1 <= fps <= 100 or min(width, height) < 1:
            raise ValueError("clip dimensions must be positive and fps between 1 and 100")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.gif = self.path.suffix.lower() == ".gif"
        self.w, self.h = width, height
        self.fps = fps
        self.temp = tempfile.TemporaryDirectory(dir=self.path.parent, prefix=".flocksim-")
        self.work = Path(self.temp.name)
        self.staged = self.work / ("output" + self.path.suffix)
        self.closed = False
        self.count = 0
        self.proc = None
        if not self.gif:
            try:
                cmd = [ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                       "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "slow",
                       "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.staged)]
                with (self.work / "encoder.log").open("wb") as log:
                    self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log)
            except BaseException:
                self.temp.cleanup()
                raise

    def write(self, arr: np.ndarray) -> None:
        if self.closed:
            raise RuntimeError("clip writer is closed")
        try:
            if _rgb(arr).shape != (self.h, self.w, 3):
                raise ValueError(f"expected a {self.w}x{self.h} RGB uint8 frame")
            if self.gif:
                Image.fromarray(arr).save(self.work / f"{self.count}.png", compress_level=1)
            else:
                assert self.proc is not None and self.proc.stdin is not None
                try:
                    self.proc.stdin.write(arr.tobytes())
                except BrokenPipeError as exc:
                    reason = (self.work / "encoder.log").read_text(errors="replace").strip()
                    raise RuntimeError(f"ffmpeg stopped accepting frames. {reason}") from exc
            self.count += 1
        except BaseException:
            self.abort()
            raise

    def _save_gif(self) -> None:
        # Sample a bounded global palette. Full frames stay on disk during
        # palette selection and enter the GIF encoder one at a time.
        size = min(self.w, 256), min(self.h, 256)
        indices = np.linspace(0, self.count - 1, min(24, self.count), dtype=int)
        strip = Image.new("RGB", (size[0], size[1] * len(indices)))
        for row, index in enumerate(indices):
            with Image.open(self.work / f"{index}.png") as frame:
                strip.paste(frame.resize(size), (0, row * size[1]))
        palette = strip.quantize(colors=256, dither=Image.Dither.NONE)
        with self.staged.open("wb") as output:
            ticks = 0
            for index in range(self.count):
                with Image.open(self.work / f"{index}.png") as frame:
                    q = frame.quantize(palette=palette, dither=Image.Dither.NONE)
                if index == 0:
                    output.writelines(GifImagePlugin.getheader(q, info={"loop": 0, "optimize": False})[0])
                end = int((index + 1) * 100 / self.fps + 0.5)
                output.writelines(GifImagePlugin.getdata(q, duration=(end - ticks) * 10, disposal=1))
                ticks = end
            output.write(b";")

    def abort(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.proc is not None:
                if self.proc.poll() is None:
                    self.proc.kill()
                if self.proc.stdin:
                    with suppress(BrokenPipeError):
                        self.proc.stdin.close()
                self.proc.wait()
        finally:
            self.temp.cleanup()

    def close(self) -> None:
        if self.closed:
            return
        try:
            if not self.count:
                raise ValueError("no frames to write")
            if self.gif:
                self._save_gif()
            else:
                assert self.proc is not None and self.proc.stdin is not None
                with suppress(BrokenPipeError):
                    self.proc.stdin.close()
                if self.proc.wait():
                    message = (self.work / "encoder.log").read_text(errors="replace")
                    raise RuntimeError(f"ffmpeg failed: {message}")
            if not self.staged.exists() or not self.staged.stat().st_size:
                raise RuntimeError("encoder produced no output")
            self.staged.replace(self.path)
        finally:
            self.abort()

    def __enter__(self) -> ClipWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()


def write_clip(frames: Iterable[np.ndarray], path: str | Path, fps: float) -> int:
    it = iter(frames)
    first = next(it, None)
    if not isinstance(first, np.ndarray) or first.ndim != 3:
        raise ValueError("a nonempty RGB sequence is required")
    h, w = first.shape[:2]
    n = 0
    with ClipWriter(path, w, h, fps) as cw:
        cw.write(first)
        n += 1
        for f in it:
            cw.write(f)
            n += 1
    return n

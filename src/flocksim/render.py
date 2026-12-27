"""Scene assembly: flock simulation, articulated rendering and post effects."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from flocksim.backdrops import BACKDROPS
from flocksim.boids import Flock
from flocksim.creatures import (
    KOI_PROFILE,
    SARDINE_PROFILE,
    bird_polygons,
    body_outline,
    butterfly_wings,
    gull_polygons,
    pectoral_fins,
    spine_points,
    tail_fin,
    xform,
)
from flocksim.presets import Preset, get_preset, with_overrides

RGBA = tuple[int, int, int, int]


def _rgba(c, a: int = 255) -> RGBA:
    return (int(c[0]), int(c[1]), int(c[2]), int(a))


def _mix(a, b, t: float):
    return tuple(float(x) + (float(y) - float(x)) * t for x, y in zip(a, b, strict=True))


class Scene:
    """A simulated wildlife scene at a fixed output resolution."""

    def __init__(self, preset: str | Preset, width: int, height: int, seed: int = 3,
                 ss: int = 2, count: int | None = None, cohesion: float | None = None,
                 alignment: float | None = None, speed: float | None = None):
        p = preset if isinstance(preset, Preset) else get_preset(preset)
        if count is not None and (not isinstance(count, int) or not 1 <= count <= 3000):
            raise ValueError("count must be between 1 and 3000")
        self.preset = with_overrides(p, count, cohesion, alignment, speed)
        if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in (width, height, seed)):
            raise ValueError("width, height and seed must be integers")
        self.w, self.h = int(width), int(height)
        if self.w < 32 or self.h < 32:
            raise ValueError("resolution must be at least 32x32")
        if not isinstance(ss, int) or not 1 <= ss <= 3:
            raise ValueError("supersampling must be 1, 2 or 3")
        self.ss = ss
        self.seed = int(seed)
        self.aspect = self.w / self.h
        rng = np.random.default_rng([self.seed & 0xFFFFFFFF, 77])
        bg = BACKDROPS[self.preset.kind](self.w, self.h, rng)
        self.bg = bg.astype(np.float32)
        self.flock = Flock(self.preset.flock, self.aspect, self.seed)
        self._setup_guides()
        self.t = 0.0
        self.trail_buf: np.ndarray | None = None
        self._trail_time: float | None = None
        if self.preset.kind == "firefly":
            self.trail_buf = np.zeros((self.h, self.w, 3), np.float32)
        if self.preset.kind == "koi":
            self.ripples: list[tuple[float, float, float, float]] = []

    # -- guides -------------------------------------------------------------
    def _setup_guides(self) -> None:
        f = self.flock
        a = self.aspect
        kind = self.preset.guide
        r = np.random.default_rng([self.seed & 0xFFFFFFFF, 5])
        ph = r.random(4) * 2 * np.pi

        def lissajous(t):
            return np.array([a * (0.5 + 0.30 * np.sin(0.37 * t + ph[0])),
                             0.46 + 0.20 * np.sin(0.61 * t + ph[1]) * np.cos(0.23 * t)])

        def wander(t):
            return np.array([a * (0.5 + 0.25 * np.sin(0.21 * t + ph[0])),
                             0.5 + 0.22 * np.sin(0.17 * t + ph[1])])

        def drift(t):
            return np.array([a * (0.5 + 0.3 * np.sin(0.15 * t + ph[2])),
                             0.45 + 0.15 * np.sin(0.2 * t + ph[3])])

        def coast(t):
            return np.array([a * (0.5 + 0.28 * np.sin(0.25 * t + ph[0])),
                             0.36 + 0.10 * np.sin(0.4 * t + ph[1])])

        def centre(t):
            return np.array([a * (0.5 + 0.06 * np.sin(0.3 * t)), 0.5 + 0.05 * np.cos(0.25 * t)])

        table = {"lissajous": lissajous, "wander": wander, "drift": drift, "coast": coast,
                 "orbit-centre": centre}
        if kind in table:
            f.guide_at = table[kind]  # type: ignore[method-assign]
        if self.preset.hunter == "circling":
            def hunter(t):
                c = centre(t)
                rr = 0.30
                return c + np.array([rr * np.cos(0.55 * t), rr * 0.8 * np.sin(0.55 * t)])
            f.hunter_at = hunter  # type: ignore[method-assign]

    # -- simulation ---------------------------------------------------------
    def step(self, dt: float) -> None:
        self.flock.step(dt)
        self.t += dt

    def warmup(self, seconds: float = 4.0, fps: float = 30.0) -> None:
        if not np.isfinite(fps) or fps <= 0 or not np.isfinite(seconds) or seconds < 0:
            raise ValueError("fps must be positive and warmup non-negative, both finite")
        dt = 1.0 / fps
        for _ in range(int(seconds * fps)):
            self.step(dt)

    # -- helpers ------------------------------------------------------------
    def _px(self, p: np.ndarray) -> np.ndarray:
        return p * self.h * self.ss

    def _depth_scale(self, i: int) -> float:
        ds = self.preset.flock.depth_spread
        return 1.0 + ds * (self.flock.depth[i] - 0.5) * 0.9

    def _order(self) -> np.ndarray:
        return np.argsort(self.flock.depth)

    # -- drawing ------------------------------------------------------------
    def render(self) -> np.ndarray:
        kind = self.preset.kind
        W, H = self.w * self.ss, self.h * self.ss
        base = Image.fromarray((np.clip(self.bg, 0, 1) * 255).astype(np.uint8), "RGB").convert("RGBA")
        if self.ss != 1:
            base = base.resize((W, H), Image.BICUBIC)
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        glow = None
        if kind == "bird":
            self._draw_birds(layer)
        elif kind == "gull":
            self._draw_gulls(layer, base)
        elif kind == "koi":
            self._draw_koi(layer, base)
        elif kind == "sardine":
            self._draw_sardines(layer)
        elif kind == "butterfly":
            self._draw_butterflies(layer, base)
        elif kind == "firefly":
            glow = self._draw_fireflies(layer)
        base.alpha_composite(layer)
        out = base.convert("RGB").resize((self.w, self.h), Image.LANCZOS)
        arr = np.asarray(out, np.float32) / 255.0
        if glow is not None:
            arr = self._firefly_post(arr, glow)
        return (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)

    def _heading(self, i: int) -> float:
        v = self.flock.vel[i]
        return float(np.arctan2(v[1], v[0]))

    def _draw_birds(self, layer: Image.Image) -> None:
        d = ImageDraw.Draw(layer)
        f = self.flock
        pos = self._px(f.pos)
        L0 = self.preset.size * self.h * self.ss
        bank = np.clip(f.turn_rate() * 3.0, -1, 1)
        t = self.t
        for i in self._order():
            L = L0 * f.size[i] * self._depth_scale(i)
            burst = 0.55 + 0.45 * np.sin(t * 1.3 + f.glide[i]) ** 2
            flap = np.sin(f.phase[i] + t * 2 * np.pi * self.preset.flap_hz * f.rate[i]) * burst
            far = 1.0 - f.depth[i]
            col = _mix((22, 14, 24), (92, 52, 70), far * 0.55)
            wing_col = _mix(col, (60, 36, 52), 0.25)
            cx, cy = pos[i]
            ang = self._heading(i)
            for poly, tag in bird_polygons(float(flap), float(bank[i])):
                c = wing_col if tag in ("wing", "wingfar", "tail") else col
                if tag == "wingfar":
                    c = _mix(c, (10, 6, 12), 0.3)
                d.polygon(xform(poly, cx, cy, ang, L), fill=_rgba(c, 245))

    def _draw_gulls(self, layer: Image.Image, base: Image.Image) -> None:
        f = self.flock
        pos = self._px(f.pos)
        L0 = self.preset.size * self.h * self.ss
        bank = np.clip(f.turn_rate() * 3.5, -1, 1)
        shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow)
        d = ImageDraw.Draw(layer)
        t = self.t
        for i in self._order():
            L = L0 * f.size[i] * self._depth_scale(i)
            glide = np.sin(t * 0.7 + f.glide[i])
            amp = 0.25 + 0.75 * max(0.0, -glide) ** 0.5
            flap = np.sin(f.phase[i] + t * 2 * np.pi * self.preset.flap_hz * f.rate[i]) * amp
            cx, cy = pos[i]
            ang = self._heading(i)
            polys = gull_polygons(float(flap), float(bank[i]))
            off = L * (0.25 + 0.5 * (1 - f.depth[i]))
            for poly, _tag in polys:
                sd.polygon(xform(poly, cx + off * 0.6, cy + off, ang, L), fill=(8, 30, 48, 70))
            b = f.depth[i]
            cols = {
                "wing": _mix((214, 222, 228), (240, 242, 244), b),
                "tail": _mix((226, 230, 234), (246, 246, 246), b),
                "tip": (38, 42, 52),
                "body": _mix((232, 236, 238), (252, 252, 250), b),
                "beak": (236, 184, 62),
            }
            for poly, tag in polys:
                d.polygon(xform(poly, cx, cy, ang, L), fill=_rgba(cols[tag]))
            # grey mantle over the back between the wings
            mantle = [(0.16, -0.07), (-0.05, -0.12), (-0.26, -0.05), (-0.26, 0.05),
                      (-0.05, 0.12), (0.16, 0.07)]
            d.polygon(xform(mantle, cx, cy, ang, L), fill=_rgba(_mix((150, 164, 178), (176, 188, 200), b), 210))
        shadow = shadow.filter(ImageFilter.GaussianBlur(self.h * self.ss * 0.006))
        base.alpha_composite(shadow)

    def _hist_px(self, i: int) -> np.ndarray:
        return self._px(self.flock.hist[:, i, :])

    def _draw_koi(self, layer: Image.Image, base: Image.Image) -> None:
        f = self.flock
        W, H = layer.size
        L0 = self.preset.size * self.h * self.ss
        t = self.t
        # ripples: soft expanding rings shed by each koi tail
        rip = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        rd = ImageDraw.Draw(rip)
        shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow)
        d = ImageDraw.Draw(layer)
        palette = [
            ((244, 238, 226), (222, 70, 38), None),     # kohaku
            ((236, 170, 52), (250, 206, 96), None),     # yamabuki ogon
            ((240, 236, 228), (214, 52, 40), (30, 28, 32)),  # showa / sanke
            ((226, 70, 40), (246, 140, 80), None),      # aka
            ((238, 236, 232), (40, 36, 40), None),      # tancho-like white/black
            ((244, 214, 120), (250, 236, 190), None),   # platinum gold
        ]
        items = []
        for i in self._order():
            L = L0 * (0.85 + 0.3 * f.size[i]) * self._depth_scale(i)
            phase = f.phase[i] + t * 2 * np.pi * self.preset.flap_hz * f.rate[i]
            pts, nrm = spine_points(self._hist_px(i), L * 0.9, 24, 0.07, 1.0, phase)
            items.append((i, L, phase, pts, nrm))
            tailp = pts[-1]
            for k in range(3):
                age = ((t * 0.35) + f.trait[i, 1] + k / 3.0) % 1.0
                rr = L * (0.25 + age * 1.1)
                al = int(70 * (1 - age) ** 1.5)
                rd.ellipse([tailp[0] - rr, tailp[1] - rr * 0.8, tailp[0] + rr, tailp[1] + rr * 0.8],
                           outline=(190, 225, 235, al), width=max(1, int(L * 0.018)))
            off = L * 0.10
            sd.polygon(body_outline(pts + np.array([off * 0.6, off]), nrm, KOI_PROFILE, L),
                       fill=(0, 0, 0, 120))
        rip = rip.filter(ImageFilter.GaussianBlur(self.ss * 0.8))
        base.alpha_composite(rip)
        shadow = shadow.filter(ImageFilter.GaussianBlur(L0 * 0.10))
        base.alpha_composite(shadow)
        for i, L, phase, pts, nrm in items:
            base_c, patch_c, dark_c = palette[int(f.variant[i] * len(palette)) % len(palette)]
            fins = pectoral_fins(pts, nrm, L, phase, 0.24, 0.19)
            for fp in fins:
                d.polygon(fp, fill=_rgba(_mix(base_c, patch_c, 0.12), 200))
            tf = tail_fin(pts, nrm, L, phase, 0.17, 0.03)
            d.polygon(tf, fill=_rgba(_mix(base_c, patch_c, 0.10), 255))
            d.line([*tf, tf[0]], fill=_rgba(_mix(base_c, (255, 255, 255), 0.35), 120), width=max(1, int(L * 0.008)))
            outline = body_outline(pts, nrm, KOI_PROFILE, L)
            d.polygon(outline, fill=_rgba(base_c))
            # pattern patches clipped to the body via a per-fish mask
            xs = [p[0] for p in outline]
            ys = [p[1] for p in outline]
            pad = int(L * 0.3) + 2
            x0, y0 = int(min(xs)) - pad, int(min(ys)) - pad
            x1, y1 = int(max(xs)) + pad, int(max(ys)) + pad
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x1), min(H, y1)
            if x1 > x0 and y1 > y0:
                mask = Image.new("L", (x1 - x0, y1 - y0), 0)
                ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in outline], fill=255)
                pat = Image.new("RGBA", mask.size, (0, 0, 0, 0))
                pd = ImageDraw.Draw(pat)
                n = len(pts) - 1
                rng = np.random.default_rng([self.seed & 0xFFFFFFFF, int(i) + 1])
                for k in range(4):
                    u = 0.12 + 0.72 * rng.random()
                    j = int(u * n)
                    side = rng.uniform(-0.6, 0.6)
                    c = pts[j] + nrm[j] * side * L * 0.10
                    rx = L * rng.uniform(0.10, 0.20)
                    ry = L * rng.uniform(0.06, 0.11)
                    col = patch_c if (dark_c is None or k % 2 == 0) else dark_c
                    if f.variant[i] > 0.16 and f.variant[i] < 0.33 and k > 1:
                        continue
                    pd.ellipse([c[0] - rx - x0, c[1] - ry - y0, c[0] + rx - x0, c[1] + ry - y0],
                               fill=_rgba(col, 235))
                pat = pat.filter(ImageFilter.GaussianBlur(float(L) * 0.012))
                m2 = np.minimum(np.asarray(mask), np.asarray(pat)[..., 3])
                pat.putalpha(Image.fromarray(m2))
                layer.alpha_composite(pat, (x0, y0))
            # dorsal shading: darker along the spine edges, highlight centre
            spine_dark = [tuple(p) for p in pts]
            d.line(spine_dark, fill=_rgba(_mix(base_c, (60, 40, 40), 0.25), 60),
                   width=max(1, int(L * 0.02)))
            # eyes and barbels
            hp, hn = pts[1], nrm[1]
            for side in (-1.0, 1.0):
                e = hp + hn * side * L * 0.05 + (pts[0] - pts[2]) * 0.02
                r = L * 0.016
                d.ellipse([e[0] - r, e[1] - r, e[0] + r, e[1] + r], fill=(20, 18, 22, 255))

    def _draw_sardines(self, layer: Image.Image) -> None:
        f = self.flock
        d = ImageDraw.Draw(layer)
        L0 = self.preset.size * self.h * self.ss
        t = self.t
        light = np.array([-0.3, -1.0])
        for i in self._order():
            L = L0 * f.size[i] * self._depth_scale(i)
            phase = f.phase[i] + t * 2 * np.pi * self.preset.flap_hz * f.rate[i]
            pts, nrm = spine_points(self._hist_px(i), L * 0.9, 14, 0.06, 1.1, phase)
            depth = f.depth[i]
            head_dir = pts[0] - pts[2]
            head_dir = head_dir / max(np.linalg.norm(head_dir), 1e-9)
            # flank flash: fish whose side faces the light glint silver
            flash = 0.5 + 0.5 * float(np.sin(phase * 0.5 + f.trait[i, 2] * 6.28))
            facing = abs(float(nrm[len(nrm) // 2] @ light))
            silver = _mix((96, 140, 160), (226, 240, 240), (0.35 + 0.65 * flash * facing) * (0.55 + 0.45 * depth))
            back = _mix((22, 58, 84), (60, 104, 124), depth)
            d.polygon(tail_fin(pts, nrm, L, phase, 0.17, 0.12), fill=_rgba(silver, 170))
            d.polygon(body_outline(pts, nrm, SARDINE_PROFILE, L), fill=_rgba(silver, 245))
            # darker dorsal stripe
            stripe = [tuple(p + n * L * 0.0) for p, n in zip(pts[:11], nrm[:11], strict=True)]
            d.line(stripe, fill=_rgba(back, 150), width=max(1, int(L * 0.035)))
            _ = head_dir

    def _draw_butterflies(self, layer: Image.Image, base: Image.Image) -> None:
        f = self.flock
        L0 = self.preset.size * self.h * self.ss
        t = self.t
        shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow)
        d = ImageDraw.Draw(layer)
        for i in self._order():
            L = L0 * f.size[i] * self._depth_scale(i)
            ph = f.phase[i] + t * 2 * np.pi * self.preset.flap_hz * f.rate[i]
            open_ = 0.5 + 0.5 * np.cos(ph)
            open_ = open_ ** 0.8
            cx, cy = self._px(f.pos[i])
            # butterflies flutter: heading wobbles with wing beat
            ang = self._heading(i) + 0.25 * np.sin(ph * 0.5 + f.trait[i, 3] * 6)
            wings = butterfly_wings(float(open_))
            off = L * (0.5 + 0.8 * (1 - f.depth[i]))
            for poly, _ in wings:
                sd.polygon(xform(poly, cx + off * 0.5, cy + off, ang, L), fill=(30, 40, 10, 80))
            hue = f.variant[i]
            orange = _mix((236, 118, 26), (246, 150, 40), hue)
            for poly, tag in wings:
                pts = xform(poly, cx, cy, ang, L)
                d.polygon(pts, fill=_rgba(orange))
                d.line([*pts, pts[0]], fill=(24, 18, 16, 255), width=max(1, int(L * 0.07)),
                       joint="curve")
                if open_ > 0.35:
                    self._monarch_detail(d, cx, cy, ang, L, poly, tag, open_)
            body = [(0.20, 0.0), (0.16, -0.035), (-0.10, -0.03), (-0.30, -0.015),
                    (-0.32, 0.015), (-0.10, 0.03), (0.16, 0.035)]
            d.polygon(xform(body, cx, cy, ang, L), fill=(20, 16, 16, 255))
            for side in (-1, 1):
                a0 = xform([(0.19, side * 0.01)], cx, cy, ang, L)[0]
                a1 = xform([(0.40, side * 0.10)], cx, cy, ang, L)[0]
                d.line([a0, a1], fill=(20, 16, 16, 255), width=max(1, int(L * 0.018)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(L0 * 0.25))
        base.alpha_composite(shadow)

    def _monarch_detail(self, d, cx, cy, ang, L, poly, tag, open_) -> None:
        side = 1.0 if poly[0][1] >= 0 else -1.0
        k = 0.10 + 0.90 * open_
        # veins radiating from the wing root
        root = (0.0, side * 0.05 * k)
        tips = ([(0.14, 0.30), (0.10, 0.46), (0.0, 0.58), (-0.08, 0.46)] if tag == "fore"
                else [(-0.18, 0.38), (-0.32, 0.38), (-0.38, 0.26), (-0.30, 0.10)])
        for tx, ty in tips:
            a = xform([root], cx, cy, ang, L)[0]
            b = xform([(tx, side * ty * k)], cx, cy, ang, L)[0]
            d.line([a, b], fill=(28, 20, 18, 220), width=max(1, int(L * 0.022)))
        # white spots along the black border
        spots = ([(0.10, 0.52), (0.02, 0.575), (-0.05, 0.50), (0.155, 0.40), (0.16, 0.28)]
                 if tag == "fore" else [(-0.39, 0.26), (-0.37, 0.17), (-0.30, 0.385), (-0.20, 0.405)])
        for sx, sy in spots:
            p = xform([(sx, side * sy * k)], cx, cy, ang, L)[0]
            r = L * 0.022
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(250, 246, 236, 240))

    def _draw_fireflies(self, layer: Image.Image | None) -> np.ndarray:
        f = self.flock
        d = ImageDraw.Draw(layer) if layer is not None else None
        t = self.t
        L0 = self.preset.size * self.h * self.ss
        glow = np.zeros((self.h, self.w, 3), np.float32)
        # Evaluate each local halo using vectors, without two full-frame grids.
        yy = np.arange(self.h, dtype=np.float32)
        xx = np.arange(self.w, dtype=np.float32)
        for i in range(f.n):
            freq = 0.25 + 0.35 * f.trait[i, 0]
            pulse = max(0.0, np.sin(2 * np.pi * freq * t + f.phase[i])) ** 3
            pulse = 0.06 + 0.94 * pulse
            depth = f.depth[i]
            x, y = f.pos[i] * self.h
            inten = pulse * (0.35 + 0.65 * depth)
            rad = L0 / self.ss * (0.9 + 1.1 * depth) * (0.7 + 0.3 * pulse)
            x0, x1 = int(max(0, x - rad * 4)), int(min(self.w, x + rad * 4 + 1))
            y0, y1 = int(max(0, y - rad * 4)), int(min(self.h, y + rad * 4 + 1))
            if x1 <= x0 or y1 <= y0:
                continue
            r2 = (xx[None, x0:x1] - x) ** 2 + (yy[y0:y1, None] - y) ** 2
            halo = np.exp(-r2 / (2 * rad * rad)) * 0.75 + np.exp(-r2 / (2 * (rad * 2.6) ** 2)) * 0.10
            core = np.exp(-r2 / (2 * (rad * 0.35) ** 2))
            col = np.array(_mix((214, 236, 96), (255, 214, 110), f.variant[i]), np.float32) / 255
            glow[y0:y1, x0:x1] += (halo[..., None] * col + core[..., None] * np.array([1.0, 0.98, 0.8])) * inten
            if d is None:
                continue
            # tiny body
            bx, by = x * self.ss, y * self.ss
            s = max(1.0, L0 * 0.5)
            d.ellipse([bx - s, by - s * 0.6, bx + s, by + s * 0.6], fill=(30, 30, 20, 160))
        assert self.trail_buf is not None
        if self._trail_time != self.t:
            self.trail_buf = self.trail_buf * 0.86 + glow * 0.22
            self._trail_time = self.t
        return glow + self.trail_buf if d is not None else self.trail_buf

    def _firefly_post(self, arr: np.ndarray, glow: np.ndarray) -> np.ndarray:
        g = Image.fromarray((np.clip(glow, 0, 4) / 4 * 255).astype(np.uint8), "RGB")
        bloom = np.asarray(g.filter(ImageFilter.GaussianBlur(self.h * 0.02)), np.float32) / 255 * 4
        lit = 1.0 - (1.0 - arr) * (1.0 - np.clip(glow, 0, 1))  # screen
        return lit + bloom * 0.45


def simulate_frames(preset: str, width: int, height: int, seed: int = 3, frames: int = 60,
                    fps: float = 30.0, warmup: float = 4.0, ss: int = 2,
                    count: int | None = None, cohesion: float | None = None,
                    alignment: float | None = None, speed: float | None = None,
                    ) -> Iterator[np.ndarray]:
    if not isinstance(frames, int) or frames <= 0:
        raise ValueError("frames must be a positive integer")
    scene = Scene(preset, width, height, seed, ss, count, cohesion, alignment, speed)
    scene.warmup(warmup, fps)
    for _ in range(frames):
        yield scene.render()
        scene.step(1.0 / fps)


def render_still(preset: str, width: int, height: int, seed: int = 3, frame: int = 30,
                 fps: float = 30.0, **kw) -> np.ndarray:
    """Render a zero-based post-warmup frame, retaining any firefly trail history."""
    if not isinstance(frame, int) or frame < 0:
        raise ValueError("frame must be a non-negative integer")
    warmup = kw.pop("warmup", 4.0)
    scene = Scene(preset, width, height, seed, **kw)
    scene.warmup(warmup, fps)
    for _ in range(frame):
        if scene.trail_buf is not None:
            # Preserve every trail update without drawing and downsampling
            # bodies or postprocessing throwaway full frames.
            scene._draw_fireflies(None)
        scene.step(1 / fps)
    return scene.render()


_CROSSFADE_BYTES = 32 * 1024**2


def render_clip(preset: str, width: int, height: int, seed: int = 3, frames: int = 90,
                fps: float = 30.0, loop: bool = False, crossfade: int | None = None,
                **kw) -> Iterator[np.ndarray]:
    """Yield frames; with ``loop`` the tail crossfades into the head for a seamless loop."""
    if type(frames) is not int or frames < 1 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("frames must be a positive integer and fps finite and positive")
    if crossfade is not None and (type(crossfade) is not int or crossfade < 1):
        raise ValueError("crossfade must be a positive integer")
    if not loop or frames == 1:
        yield from simulate_frames(preset, width, height, seed, frames, fps, **kw)
        return
    cf = crossfade if crossfade is not None else max(4, min(frames // 3, int(fps * 0.75)))
    cf = min(cf, frames - 1)
    # Keep the head only. Spill large sequences beyond the in-memory budget
    # and mix the tail as each new frame arrives.
    with tempfile.SpooledTemporaryFile(max_size=_CROSSFADE_BYTES) as head:
        if cf * width * height * 3 > _CROSSFADE_BYTES:
            head.rollover()
        for k, fr in enumerate(simulate_frames(preset, width, height, seed, frames + cf, fps, **kw)):
            if k < cf:
                head.write(memoryview(np.ascontiguousarray(fr)))
            elif k < frames:
                yield fr
            else:
                if k == frames:
                    head.seek(0)
                start = np.frombuffer(head.read(fr.nbytes), np.uint8).reshape(fr.shape)
                a = (k - frames + 1) / (cf + 1)
                mix = fr.astype(np.float32) * (1 - a) + start.astype(np.float32) * a
                yield (mix + 0.5).astype(np.uint8)

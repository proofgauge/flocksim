"""Painted backgrounds for the six wildlife presets (float RGB, 0..1)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _grid(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    y = (np.arange(h, dtype=np.float32) + 0.5) / h
    x = (np.arange(w, dtype=np.float32) + 0.5) / w
    return np.meshgrid(x, y)


def _ramp(t: np.ndarray, stops: list[tuple[float, tuple[float, float, float]]]) -> np.ndarray:
    pos = np.array([s[0] for s in stops], np.float32)
    cols = np.array([s[1] for s in stops], np.float32)
    out = np.empty(t.shape + (3,), np.float32)
    for c in range(3):
        out[..., c] = np.interp(t, pos, cols[:, c])
    return out


def _hex(s: str) -> tuple[float, float, float]:
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def value_noise(w: int, h: int, cells: int, rng: np.random.Generator) -> np.ndarray:
    g = rng.random((cells + 1, max(2, int(cells * w / h)) + 1)).astype(np.float32)
    img = Image.fromarray((g * 255).astype(np.uint8), "L").resize((w, h), Image.BICUBIC)
    return np.asarray(img, np.float32) / 255.0


def fbm(w: int, h: int, rng: np.random.Generator, base: int = 3, octaves: int = 4) -> np.ndarray:
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        out += amp * value_noise(w, h, base * 2 ** o, rng)
        tot += amp
        amp *= 0.5
    out /= tot
    return (out - out.min()) / max(1e-6, float(out.max() - out.min()))


def grain(img: np.ndarray, rng: np.random.Generator, amount: float = 0.012) -> np.ndarray:
    h, w = img.shape[:2]
    g = rng.normal(0, amount, (h, w, 1)).astype(np.float32)
    return np.clip(img + g, 0, 1)


def vignette(img: np.ndarray, strength: float = 0.35) -> np.ndarray:
    h, w = img.shape[:2]
    x, y = _grid(w, h)
    r = np.sqrt(((x - 0.5) * 1.05) ** 2 + ((y - 0.5) * 1.0) ** 2)
    v = 1.0 - strength * np.clip((r - 0.25) / 0.55, 0, 1) ** 1.6
    return img * v[..., None]


# --------------------------------------------------------------------------
def dusk_sky(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    x, y = _grid(w, h)
    sky = _ramp(y, [
        (0.0, _hex("1b1f45")),
        (0.28, _hex("4a3a6b")),
        (0.52, _hex("9a5570")),
        (0.72, _hex("e08a5a")),
        (0.86, _hex("f6bd74")),
        (1.0, _hex("f3a55e")),
    ])
    # sun glow low on the horizon, slightly off centre
    sx, sy = 0.62, 0.84
    d = np.sqrt(((x - sx) * w / h) ** 2 + (y - sy) ** 2)
    glow = np.exp(-(d / 0.16) ** 2) * 0.55 + np.exp(-(d / 0.45) ** 2) * 0.25
    sky += glow[..., None] * np.array([1.0, 0.72, 0.38], np.float32) * 0.6
    # high wispy clouds lit from below
    n = fbm(w, h, rng, 3, 5)
    band = np.exp(-((y - 0.30) / 0.22) ** 2)
    streak = np.clip((n - 0.52) * 3.0, 0, 1) * band
    sky = sky * (1 - 0.25 * streak[..., None]) + streak[..., None] * np.array([0.62, 0.42, 0.55]) * 0.35
    # distant rolling hills / tree line silhouette
    ridge = 0.905 + 0.018 * np.sin(x * 9.0 + 1.0) + 0.012 * np.sin(x * 23.0 + 0.3) \
        + 0.006 * np.sin(x * 61.0)
    hill = np.clip((y - ridge) * h / 1.5, 0, 1)
    sky = sky * (1 - hill[..., None]) + hill[..., None] * np.array(_hex("2a1a2e"))
    return grain(np.clip(sky, 0, 1), rng, 0.006)


def koi_water(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    x, y = _grid(w, h)
    base = _ramp(y * 0.6 + x * 0.4, [
        (0.0, _hex("0d2236")),
        (0.5, _hex("0a1a2c")),
        (1.0, _hex("06101d")),
    ])
    n = fbm(w, h, rng, 2, 5)
    base += (n - 0.5)[..., None] * np.array([0.02, 0.05, 0.07])
    # soft sky reflection pool
    d = np.sqrt(((x - 0.35) * w / h) ** 2 + (y - 0.3) ** 2)
    base += np.exp(-(d / 0.5) ** 2)[..., None] * np.array([0.03, 0.06, 0.08])
    # faint caustic web
    c = np.sin(x * 38 + 2.0 * np.sin(y * 21)) * np.sin(y * 33 + 2.0 * np.sin(x * 17))
    caus = np.clip(c, 0, 1) ** 6
    base += caus[..., None] * np.array([0.05, 0.09, 0.10])
    img = vignette(np.clip(base, 0, 1), 0.45)

    # lily pads
    pil = Image.fromarray((img * 255).astype(np.uint8), "RGB")
    pads = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    shadow = Image.new("L", (w, h), 0)
    sd = ImageDraw.Draw(shadow)
    pd = ImageDraw.Draw(pads)
    spots = [(0.08, 0.14, 0.13), (0.90, 0.82, 0.16), (0.78, 0.08, 0.09), (0.16, 0.90, 0.10),
             (0.95, 0.40, 0.07)]
    for k, (px, py, pr) in enumerate(spots):
        cx, cy, r = px * w, py * h, pr * h
        sd.ellipse([cx - r + 0.02 * h, cy - r * 0.9 + 0.03 * h, cx + r + 0.02 * h,
                    cy + r * 0.9 + 0.03 * h], fill=150)
        notch = rng.uniform(0, 360)
        pd.pieslice([cx - r, cy - r * 0.9, cx + r, cy + r * 0.9], notch + 28, notch + 360,
                    fill=(34, 74, 52, 255))
        # lighter rim and radial veins
        for a in np.linspace(0, 2 * np.pi, 15, endpoint=False):
            a2 = np.degrees(a)
            if notch < a2 % 360 < notch + 28:
                continue
            pd.line([cx, cy, cx + np.cos(a) * r * 0.92, cy + np.sin(a) * r * 0.83],
                    fill=(58, 104, 66, 200), width=max(1, int(h * 0.0025)))
        pd.ellipse([cx - r * 0.18, cy - r * 0.16, cx + r * 0.18, cy + r * 0.16],
                   fill=(48, 92, 58, 255))
        if k in (0, 1):  # lotus blossom
            fx, fy = cx + r * 0.7, cy - r * 0.8
            fr = r * 0.36
            for a in np.linspace(0, 2 * np.pi, 9, endpoint=False):
                pd.ellipse([fx + np.cos(a) * fr * 0.55 - fr * 0.42,
                            fy + np.sin(a) * fr * 0.55 - fr * 0.42,
                            fx + np.cos(a) * fr * 0.55 + fr * 0.42,
                            fy + np.sin(a) * fr * 0.55 + fr * 0.42], fill=(236, 190, 204, 255))
            pd.ellipse([fx - fr * 0.22, fy - fr * 0.22, fx + fr * 0.22, fy + fr * 0.22],
                       fill=(246, 214, 130, 255))
    shadow = shadow.filter(ImageFilter.GaussianBlur(h * 0.02))
    pil.paste(Image.new("RGB", (w, h), (0, 0, 0)), (0, 0), shadow)
    pil.paste(pads, (0, 0), pads)
    return grain(np.asarray(pil, np.float32) / 255.0, rng, 0.006)


def meadow_sun(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    x, y = _grid(w, h)
    base = _ramp(y, [
        (0.0, _hex("f3dfa0")),
        (0.35, _hex("cdbf6e")),
        (0.7, _hex("7f9a4a")),
        (1.0, _hex("4d6e34")),
    ])
    # warm sunlight from upper left
    d = np.sqrt(((x - 0.15) * w / h) ** 2 + (y + 0.05) ** 2)
    base += np.exp(-(d / 0.55) ** 2)[..., None] * np.array([0.35, 0.28, 0.12])
    n = fbm(w, h, rng, 3, 4)
    base += (n - 0.5)[..., None] * 0.08
    pil = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8), "RGB")
    bok = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bok)
    for _ in range(70):
        bx, by = rng.random() * w, rng.random() * h
        r = rng.uniform(0.015, 0.07) * h
        warm = rng.random()
        col = (255, 236, 170) if warm < 0.5 else ((214, 232, 140) if warm < 0.8 else (255, 210, 150))
        bd.ellipse([bx - r, by - r, bx + r, by + r], fill=(*col, int(rng.uniform(25, 80))))
    bok = bok.filter(ImageFilter.GaussianBlur(h * 0.012))
    pil.paste(bok, (0, 0), bok)
    # soft grass blades at the bottom
    gr = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(gr)
    for _ in range(int(w / 6)):
        gx = rng.random() * w
        gh = rng.uniform(0.08, 0.28) * h
        bend = rng.uniform(-0.06, 0.06) * h
        shade = int(rng.uniform(40, 90))
        gd.line([gx, h, gx + bend * 0.4, h - gh * 0.6, gx + bend, h - gh],
                fill=(shade // 2, shade, shade // 3, 150), width=max(1, int(h * 0.004)))
    for _ in range(18):  # wildflower heads
        fx, fy = rng.random() * w, h - rng.uniform(0.03, 0.18) * h
        r = rng.uniform(0.006, 0.012) * h
        col = (250, 240, 220) if rng.random() < 0.5 else (236, 190, 220)
        gd.ellipse([fx - r, fy - r, fx + r, fy + r], fill=(*col, 190))
    gr = gr.filter(ImageFilter.GaussianBlur(h * 0.004))
    pil.paste(gr, (0, 0), gr)
    return grain(vignette(np.asarray(pil, np.float32) / 255.0, 0.3), rng, 0.006)


def indigo_dusk(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    x, y = _grid(w, h)
    base = _ramp(y, [
        (0.0, _hex("070b24")),
        (0.45, _hex("10183c")),
        (0.75, _hex("1a2450")),
        (0.9, _hex("23284a")),
        (1.0, _hex("0c1024")),
    ])
    # last amber band at the horizon behind the meadow
    band = np.exp(-((y - 0.72) / 0.07) ** 2)
    base += band[..., None] * np.array([0.20, 0.12, 0.05])
    # stars
    pil = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8), "RGB")
    sd = ImageDraw.Draw(pil)
    for _ in range(int(w * h / 2600)):
        sx, sy = rng.random() * w, rng.random() * h * 0.6
        b = int(rng.uniform(90, 220))
        r = rng.uniform(0.4, 1.2)
        sd.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(b, b, min(255, b + 20)))
    # distant tree line
    tl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    td = ImageDraw.Draw(tl)
    ridge = 0.74 + 0.02 * np.sin(x[0] * 11) + 0.012 * np.sin(x[0] * 29 + 2)
    pts = [(float(x[0, i] * w), float(ridge[i] * h)) for i in range(w)]
    td.polygon([(0, h), *pts, (w, h)], fill=(8, 12, 26, 255))
    for _ in range(9):
        tx = rng.random() * w
        th = rng.uniform(0.08, 0.18) * h
        tw = th * rng.uniform(0.35, 0.55)
        top = (0.75 * h) - th
        td.polygon([(tx - tw / 2, 0.77 * h), (tx, top), (tx + tw / 2, 0.77 * h)],
                   fill=(8, 12, 26, 255))
    pil.paste(tl, (0, 0), tl)
    # foreground meadow silhouette with tall grasses
    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg)
    fd.rectangle([0, 0.90 * h, w, h], fill=(5, 8, 18, 255))
    for _ in range(int(w / 3)):
        gx = rng.random() * w
        gh = rng.uniform(0.06, 0.22) * h
        bend = rng.uniform(-0.05, 0.05) * h
        fd.line([gx, h, gx + bend * 0.5, h - gh * 0.55, gx + bend, h - gh],
                fill=(6, 9, 20, 255), width=max(1, int(h * 0.003)))
    fg = fg.filter(ImageFilter.GaussianBlur(0.6))
    pil.paste(fg, (0, 0), fg)
    return grain(vignette(np.asarray(pil, np.float32) / 255.0, 0.4), rng, 0.005)


def coastal_sky(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    x, y = _grid(w, h)
    horizon = 0.66
    sky = _ramp(y, [
        (0.0, _hex("3f7fc4")),
        (0.35, _hex("78aadd")),
        (horizon, _hex("d6e6f0")),
        (1.0, _hex("d6e6f0")),
    ])
    sea = _ramp(np.clip((y - horizon) / (1 - horizon), 0, 1), [
        (0.0, _hex("5f9fb8")),
        (0.25, _hex("2d7396")),
        (1.0, _hex("12425f")),
    ])
    m = (y > horizon)[..., None]
    img = np.where(m, sea, sky)
    # clouds
    n = fbm(w, h, rng, 3, 5)
    cl = np.clip((n - 0.55) * 3.2, 0, 1) * np.exp(-((y - 0.25) / 0.2) ** 2)
    img = img * (1 - 0.8 * cl[..., None]) + 0.8 * cl[..., None] * np.array([0.97, 0.97, 0.98])
    # sun glitter path on the water
    glit = np.exp(-((x - 0.7) / 0.08) ** 2) * (y > horizon) * (0.5 + 0.5 * np.sin(y * 420) ** 2)
    img += glit[..., None] * np.array([0.35, 0.34, 0.28]) * 0.5
    # wave lines
    waves = (np.sin(y * h * 0.55 + np.sin(x * 30) * 2.0) > 0.93) & (y > horizon)
    img += waves[..., None] * np.array([0.12, 0.14, 0.14]) * np.clip((y - horizon) * 3, 0, 1)[..., None]
    # distant headland
    head = (x < 0.22) & (y > horizon - 0.06 * np.clip((0.22 - x) / 0.22, 0, 1) ** 0.7) & (y < horizon + 0.01)
    img = np.where(head[..., None], np.array(_hex("5d6f86")) * 0.9, img)
    return grain(np.clip(img, 0, 1).astype(np.float32), rng, 0.005)


def deep_ocean(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    x, y = _grid(w, h)
    base = _ramp(y, [
        (0.0, _hex("1d7f9c")),
        (0.3, _hex("11607f")),
        (0.7, _hex("0a3c5c")),
        (1.0, _hex("05243c")),
    ])
    base[..., 1] += 0.03 * (1 - y)
    # god rays from the surface, slanted
    rays = np.zeros((h, w), np.float32)
    for src, ang, wid, amp in [
        (0.30, 0.22, 0.035, 0.9), (0.46, 0.18, 0.02, 0.6), (0.62, 0.26, 0.05, 0.8),
        (0.80, 0.20, 0.025, 0.55), (0.12, 0.24, 0.03, 0.6),
    ]:
        line = src + ang * y
        dd = (x - line) * (w / h)
        rays += amp * np.exp(-(dd / wid) ** 2) * np.exp(-y * 1.6)
    shimmer = 0.85 + 0.15 * np.sin(x * 70 + y * 9)
    rays *= shimmer
    base += rays[..., None] * np.array([0.35, 0.62, 0.62])
    # bright surface shimmer at top
    base += np.exp(-(y / 0.06) ** 2)[..., None] * np.array([0.25, 0.4, 0.4])
    # suspended particles / marine snow
    pil = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8), "RGB")
    pd = ImageDraw.Draw(pil, "RGBA")
    for _ in range(int(w * h / 1800)):
        px, py = rng.random() * w, rng.random() * h
        r = rng.uniform(0.5, 1.6)
        a = int(rng.uniform(30, 110))
        pd.ellipse([px - r, py - r, px + r, py + r], fill=(200, 240, 240, a))
    return grain(vignette(np.asarray(pil, np.float32) / 255.0, 0.45), rng, 0.006)


BACKDROPS = {
    "bird": dusk_sky,
    "koi": koi_water,
    "butterfly": meadow_sun,
    "firefly": indigo_dusk,
    "gull": coastal_sky,
    "sardine": deep_ocean,
}

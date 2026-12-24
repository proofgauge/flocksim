"""Articulated creature drawing: birds, gulls, koi, sardines, butterflies, fireflies.

All drawing happens on a supersampled RGBA layer in pixel coordinates; the caller
downsamples for antialiasing. Local creature coordinates use +x forward (head)
and +y to the creature's right, in units of body length L.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

Pt = tuple[float, float]


def xform(pts, cx: float, cy: float, ang: float, L: float) -> list[Pt]:
    c, s = np.cos(ang), np.sin(ang)
    return [(cx + (px * c - py * s) * L, cy + (px * s + py * c) * L) for px, py in pts]


def bez(p0, p1, p2, p3, n: int = 14) -> list[Pt]:
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
    pts = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3
    return [(float(a), float(b)) for a, b in pts]


# --------------------------------------------------------------------------
# Birds
# --------------------------------------------------------------------------
def bird_polygons(flap: float, bank: float, spread: float = 1.0) -> list[tuple[list[Pt], str]]:
    """Top-view bird. flap in [-1, 1] (1 = wings raised / swept forward)."""
    out: list[tuple[list[Pt], str]] = []
    tail = [(-0.30, -0.045), (-0.56, -0.12), (-0.52, -0.03), (-0.57, 0.0), (-0.52, 0.03),
            (-0.56, 0.12), (-0.30, 0.045)]
    out.append((tail, "tail"))
    sweep = 0.10 + 0.10 * flap
    for side in (-1.0, 1.0):
        far = (bank > 0.05 and side < 0) or (bank < -0.05 and side > 0)
        tag = "wingfar" if far else "wing"
        fore = 1.0 - 0.45 * abs(bank) if far else 1.0
        span = (0.42 + 0.50 * (0.5 + 0.5 * np.cos(flap * 1.25))) * spread * fore
        fwd = 0.10 * flap
        sh = (0.16, side * 0.06)
        wrist = (0.10 + fwd - 0.10 * span, side * (0.06 + span * 0.55))
        tip = (-0.02 + fwd - sweep * span, side * (0.06 + span))
        lead = bez(sh, (0.22 + fwd, side * (0.06 + span * 0.3)),
                   (0.16 + fwd, side * (0.06 + span * 0.8)), tip, 10)
        trail: list[Pt] = []
        for k, f in enumerate(np.linspace(0.0, 1.0, 6)[1:]):
            bx = tip[0] + (wrist[0] - tip[0]) * f * 0.9
            by = tip[1] + (wrist[1] - tip[1]) * f * 0.9
            notch = 0.035 if k % 2 == 0 else 0.0
            trail.append((bx + 0.02 * span, by - side * notch))
        inner = bez(wrist, (-0.12, side * (0.06 + span * 0.42)), (-0.30, side * 0.10),
                    (-0.30, side * 0.05), 8)
        out.append((lead + trail + inner, tag))
    body = bez((0.52, 0.0), (0.50, -0.055), (0.34, -0.085), (0.12, -0.08), 8)
    body += bez((0.12, -0.08), (-0.10, -0.075), (-0.26, -0.05), (-0.36, 0.0), 6)
    body += bez((-0.36, 0.0), (-0.26, 0.05), (-0.10, 0.075), (0.12, 0.08), 6)
    body += bez((0.12, 0.08), (0.34, 0.085), (0.50, 0.055), (0.52, 0.0), 8)
    out.append((body, "body"))
    head = [(0.36 + 0.075 * np.cos(a), 0.062 * np.sin(a))
            for a in np.linspace(0, 2 * np.pi, 14, endpoint=False)]
    out.append((head, "body"))
    return out


def gull_polygons(flap: float, bank: float) -> list[tuple[list[Pt], str]]:
    """Gull seen from above: long, slightly cranked wings with dark tips."""
    out: list[tuple[list[Pt], str]] = []
    tail = [(-0.28, -0.05), (-0.52, -0.10), (-0.54, 0.10), (-0.28, 0.05)]
    out.append((tail, "tail"))
    for side in (-1.0, 1.0):
        far = (bank > 0.05 and side < 0) or (bank < -0.05 and side > 0)
        fore = 1.0 - 0.4 * abs(bank) if far else 1.0
        span = (0.55 + 0.45 * (0.5 + 0.5 * np.cos(flap * 1.2))) * fore
        fwd = 0.08 * flap
        sh = (0.14, side * 0.06)
        elbow = (0.16 + fwd, side * (0.06 + 0.45 * span))
        tip = (-0.04 + fwd, side * (0.06 + span))
        lead = bez(sh, (0.24 + fwd, side * 0.2), (elbow[0] + 0.05, elbow[1]), tip, 12)
        trail = bez(tip, (-0.12 + fwd, side * (0.06 + 0.8 * span)),
                    (-0.10, side * (0.06 + 0.35 * span)), (-0.26, side * 0.05), 12)
        out.append((lead + trail, "wing"))
        tip_poly = [tip, (tip[0] + 0.03, tip[1] - side * 0.10 * span),
                    (-0.05 + fwd, side * (0.06 + 0.80 * span)),
                    (-0.11 + fwd, side * (0.06 + 0.80 * span)),
                    (tip[0] - 0.05, tip[1] - side * 0.02)]
        out.append((tip_poly, "tip"))
    body = bez((0.56, 0.0), (0.52, -0.05), (0.34, -0.08), (0.10, -0.075), 8)
    body += bez((0.10, -0.075), (-0.12, -0.07), (-0.26, -0.05), (-0.34, 0.0), 6)
    body += bez((-0.34, 0.0), (-0.26, 0.05), (-0.12, 0.07), (0.10, 0.075), 6)
    body += bez((0.10, 0.075), (0.34, 0.08), (0.52, 0.05), (0.56, 0.0), 8)
    out.append((body, "body"))
    out.append(([(0.52, -0.018), (0.63, 0.0), (0.52, 0.018)], "beak"))
    return out


# --------------------------------------------------------------------------
# Fish
# --------------------------------------------------------------------------
KOI_PROFILE = np.array([
    [0.50, 0.0], [0.47, 0.050], [0.40, 0.098], [0.28, 0.128], [0.12, 0.134],
    [-0.04, 0.118], [-0.18, 0.088], [-0.30, 0.056], [-0.40, 0.038],
])
SARDINE_PROFILE = np.array([
    [0.50, 0.0], [0.44, 0.035], [0.34, 0.062], [0.18, 0.078], [0.0, 0.076],
    [-0.16, 0.062], [-0.30, 0.040], [-0.40, 0.024],
])


def spine_points(hist: np.ndarray, length: float, n: int, wave_amp: float, wave_k: float,
                 phase: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample a distance-spaced centreline of ``length`` back along ``hist``.

    ``hist`` is newest-first positions in pixels. Returns points (n+1, 2) head->tail
    with a travelling lateral undulation, and unit normals.
    """
    seg = np.linalg.norm(np.diff(hist, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    s = np.linspace(0, length, n + 1)
    if total < 1e-6:
        base = hist[0][None] - np.array([1.0, 0.0])[None] * s[:, None]
    else:
        ss = np.minimum(s, total)
        base = np.stack([np.interp(ss, cum, hist[:, 0]), np.interp(ss, cum, hist[:, 1])], 1)
        if s[-1] > total:
            k = min(len(hist) - 1, 4)
            d = hist[-1] - hist[-1 - k] if k > 0 else hist[0] - hist[-1]
            dn = np.linalg.norm(d)
            if dn < 1e-6:
                d = hist[0] - hist[-1]
                dn = np.linalg.norm(d)
            dirv = d / dn if dn > 1e-6 else np.array([-1.0, 0.0])
            extra = s > total
            base[extra] = hist[-1][None] + dirv[None] * (s[extra] - total)[:, None]
    tang = np.gradient(base, axis=0)
    tang = tang / np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    u = s / length
    env = 0.12 + 0.88 * u ** 1.6
    off = wave_amp * length * env * np.sin(wave_k * u * 2 * np.pi - phase)
    pts = base + nrm * off[:, None]
    tang = np.gradient(pts, axis=0)
    tang = tang / np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    return pts, nrm


def body_outline(pts: np.ndarray, nrm: np.ndarray, profile: np.ndarray, L: float,
                 width: float = 1.0) -> list[Pt]:
    n = len(pts) - 1
    u = np.linspace(0, 1, n + 1)
    pu = (0.5 - profile[:, 0]) / 0.9
    half = np.interp(u, pu, profile[:, 1]) * L * width
    left = pts + nrm * half[:, None]
    right = pts - nrm * half[:, None]
    return [tuple(p) for p in left] + [tuple(p) for p in right[::-1]]


def tail_fin(pts: np.ndarray, nrm: np.ndarray, L: float, phase: float, spread: float,
             fork: float) -> list[Pt]:
    end = pts[-1]
    t = pts[-1] - pts[-3]
    t = t / max(np.linalg.norm(t), 1e-9)
    nm = np.array([-t[1], t[0]])
    sway = 0.25 * np.sin(phase + 0.8)
    t2 = t * np.cos(sway) + nm * np.sin(sway)
    n2 = np.array([-t2[1], t2[0]])

    def P(a, b):
        q = end + t2 * a * L + n2 * b * L
        return (float(q[0]), float(q[1]))

    poly = bez(P(0, 0.02), P(0.10, spread * 0.55), P(0.22, spread * 0.95), P(0.34, spread), 8)
    poly += bez(P(0.34, spread), P(0.26, spread * 0.4), P(0.22, fork), P(0.34 - fork, 0.0), 6)
    poly += bez(P(0.34 - fork, 0.0), P(0.22, -fork), P(0.26, -spread * 0.4), P(0.34, -spread), 6)
    poly += bez(P(0.34, -spread), P(0.22, -spread * 0.95), P(0.10, -spread * 0.55), P(0, -0.02), 8)
    return poly


def pectoral_fins(pts: np.ndarray, nrm: np.ndarray, L: float, phase: float,
                  at: float = 0.22, size: float = 0.22) -> list[list[Pt]]:
    i = int(round(at * (len(pts) - 1)))
    base = pts[i]
    nm = nrm[i]
    back = np.array([nm[1], -nm[0]])
    fins = []
    flut = 0.15 * np.sin(phase * 0.7)
    for side in (-1.0, 1.0):
        m = nm * side
        root = base + m * 0.07 * L
        tip = root + m * size * L * (0.9 + flut) + back * size * L * 1.3
        rear = root + back * size * L * 0.9 + m * size * L * 0.25
        poly = bez(tuple(root), tuple(root + m * size * L * 0.9 + back * size * L * 0.3),
                   tuple(tip), tuple(tip + back * size * L * 0.2), 6)
        poly += bez(tuple(tip + back * size * L * 0.2), tuple(rear),
                    tuple(root + back * size * L * 0.5), tuple(root), 6)
        fins.append(poly)
    return fins


# --------------------------------------------------------------------------
# Butterflies
# --------------------------------------------------------------------------
def butterfly_wings(open_: float) -> list[tuple[list[Pt], str]]:
    """Monarch from above. open_ 0 (closed, edge-on) .. 1 (fully open)."""
    k = 0.10 + 0.90 * open_
    out = []
    for side in (-1.0, 1.0):
        fore = bez((0.06, side * 0.03), (0.22, side * 0.22), (0.17, side * 0.50),
                   (0.00, side * 0.62), 9)
        fore += bez((0.00, side * 0.62), (-0.10, side * 0.52), (-0.12, side * 0.28),
                    (-0.06, side * 0.07), 9)
        hind = bez((-0.02, side * 0.04), (-0.10, side * 0.32), (-0.28, side * 0.44),
                   (-0.41, side * 0.31), 9)
        hind += bez((-0.41, side * 0.31), (-0.42, side * 0.12), (-0.26, side * 0.04),
                    (-0.02, side * 0.04), 9)
        out.append(([(x, y * k) for x, y in fore], "fore"))
        out.append(([(x, y * k) for x, y in hind], "hind"))
    return out


def blur_layer(layer: Image.Image, radius: float) -> Image.Image:
    return layer.filter(ImageFilter.GaussianBlur(radius))

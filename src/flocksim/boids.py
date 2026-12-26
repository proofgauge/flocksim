"""Vectorized NumPy boids: Reynolds separation, alignment and cohesion plus
predator, attractor, flow-field, orbit and boundary steering."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class FlockParams:
    count: int = 120
    sep_radius: float = 0.028  # fraction of frame height
    neigh_radius: float = 0.09
    fov_cos: float = -0.6  # neighbours behind are ignored below this cosine
    separation: float = 1.6
    alignment: float = 1.0
    cohesion: float = 0.8
    flow: float = 0.6  # curl-noise flow field weight
    flow_scale: float = 2.2
    attractor: float = 0.0  # pull toward a moving guide point
    orbit: float = 0.0  # tangential swirl around the guide
    orbit_radius: float = 0.22
    predator: float = 0.0  # flee weight
    predator_radius: float = 0.18
    cruise: float = 0.16  # preferred speed, frame heights per second
    max_force: float = 1.4
    max_turn: float = 4.5  # radians per second
    margin: float = 0.06
    boundary: float = 2.5
    depth_spread: float = 0.0  # 0..1, size / haze variation


def _limit(v: np.ndarray, m: float) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v * np.minimum(1.0, m / np.maximum(n, 1e-9))


def curl_flow(p: np.ndarray, t: float, scale: float, seed: float) -> np.ndarray:
    """Divergence-free flow from the curl of a smooth trigonometric potential."""
    x = p[:, 0] * scale
    y = p[:, 1] * scale
    # psi = sin(a x + t) cos(b y - 0.7 t) + 0.5 sin(c (x + y) + 0.4 t + s)
    a, b, c = 1.0, 1.3, 0.7
    s = seed
    dpsi_dx = a * np.cos(a * x + 0.6 * t + s) * np.cos(b * y - 0.7 * t) + \
        0.5 * c * np.cos(c * (x + y) + 0.4 * t + s)
    dpsi_dy = -b * np.sin(a * x + 0.6 * t + s) * np.sin(b * y - 0.7 * t) + \
        0.5 * c * np.cos(c * (x + y) + 0.4 * t + s)
    return np.stack([dpsi_dy, -dpsi_dx], axis=1)


class Flock:
    """A 2D flock of agents with per-agent phase, depth and a position history."""

    HISTORY = 96

    def __init__(self, params: FlockParams, aspect: float, seed: int, rng_stream: int = 0):
        if not isinstance(params.count, int) or not 1 <= params.count <= 3000:
            raise ValueError("count must be a whole number from 1 to 3000")
        if not math.isfinite(aspect) or aspect <= 0:
            raise ValueError("aspect must be positive and finite")
        if not all(math.isfinite(x) for x in vars(params).values()):
            raise ValueError("flock parameters must be finite")
        if min(params.cruise, params.sep_radius, params.neigh_radius, params.max_turn, params.max_force) < 0:
            raise ValueError("cruise, radii and limits must be non-negative")
        if params.predator > 0 and params.predator_radius <= 0:
            raise ValueError("predator avoidance requires a positive radius")
        self.p = params
        self.aspect = float(aspect)
        self.rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, rng_stream])
        n = int(params.count)
        self.n = n
        r = self.rng
        cx = aspect * (0.35 + 0.3 * r.random())
        cy = 0.35 + 0.3 * r.random()
        spread = 0.18
        self.pos = np.stack([cx + r.normal(0, spread * 1.4, n), cy + r.normal(0, spread, n)], 1)
        ang = r.random(n) * 2 * np.pi + r.normal(0, 0.5, n) * 0.3
        self.vel = np.stack([np.cos(ang), np.sin(ang)], 1) * params.cruise
        self.phase = r.random(n) * 2 * np.pi
        self.rate = 0.85 + 0.3 * r.random(n)  # individual wing-beat / tail-beat rate
        self.depth = r.random(n)  # 0 far .. 1 near
        self.size = 0.8 + 0.4 * r.random(n)
        self.variant = r.random(n)
        self.trait = r.random((n, 4))
        self.glide = r.random(n) * 2 * np.pi
        self.hist = np.repeat(self.pos[None], self.HISTORY, axis=0)
        self.t = 0.0
        self.seed_f = float(r.random() * 10.0)
        self.guide = np.array([aspect * 0.5, 0.5])
        self.hunter = np.array([-1.0, -1.0])

    # -- steering targets -------------------------------------------------
    def guide_at(self, t: float) -> np.ndarray:
        return self.guide

    def hunter_at(self, t: float) -> np.ndarray:
        return self.hunter

    def _neighbour_forces(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact row-wise rules, with bounded scratch space even for a dense flock."""
        p = self.p
        pos, vel = self.pos, self.vel
        heading = vel / np.maximum(np.linalg.norm(vel, axis=1, keepdims=True), 1e-9)
        sep, ali, coh = (np.zeros_like(pos) for _ in range(3))
        radius2 = max(p.sep_radius, p.neigh_radius) ** 2
        # A 3000-agent interaction matrix has nine million entries. Limit
        # each block to about 128k candidates before building vector data.
        block = max(1, 131072 // self.n)
        for start in range(0, self.n, block):
            stop = min(start + block, self.n)
            n = stop - start
            delta = pos[start:stop]
            d2 = (delta[:, 0, None] - pos[:, 0]) ** 2 + (delta[:, 1, None] - pos[:, 1]) ** 2
            d2[np.arange(n), np.arange(start, stop)] = np.inf
            row, j = np.nonzero(d2 < radius2)
            if not len(j):
                continue
            i = start + row
            dist = np.sqrt(d2[row, j])
            unit = (pos[j] - pos[i]) / np.maximum(dist, 1e-9)[:, None]
            visible = (unit * heading[i]).sum(axis=1) > p.fov_cos
            neighbours = (dist < p.neigh_radius) & visible
            count = np.bincount(row[neighbours], minlength=n)
            for target, values in ((ali, vel), (coh, pos)):
                for axis in range(2):
                    total = np.bincount(row[neighbours], values[j[neighbours], axis], minlength=n)
                    diff = total / np.maximum(count, 1) - values[start:stop, axis]
                    target[start:stop, axis] = np.where(count > 0, diff, 0.0)

            # A coincident pair has no geometric direction. Give it one
            # reproducible axis and opposite signs, without consuming RNG.
            overlap = dist == 0
            if overlap.any():
                angle = (i[overlap] + j[overlap]) * 2.399963229728653
                axis = np.stack([np.cos(angle), np.sin(angle)], axis=1)
                unit[overlap] = axis * np.sign(j[overlap] - i[overlap])[:, None]
            weight = np.maximum(0.0, p.sep_radius - dist) / np.maximum(dist, 1e-4)
            for axis in range(2):
                sep[start:stop, axis] = -np.bincount(row, unit[:, axis] * weight, minlength=n)
        return sep, ali, coh

    def step(self, dt: float) -> None:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        p = self.p
        pos, vel = self.pos, self.vel
        sep, ali, coh = self._neighbour_forces()

        def norm(v: np.ndarray) -> np.ndarray:
            return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

        cruise = p.cruise * (0.85 + 0.3 * self.trait[:, 0:1])
        steer = (
            p.separation * norm(sep) * (np.linalg.norm(sep, axis=1) > 1e-9)[:, None]
            + p.alignment * norm(ali) * (np.linalg.norm(ali, axis=1) > 1e-9)[:, None]
            + p.cohesion * norm(coh) * (np.linalg.norm(coh, axis=1) > 1e-9)[:, None]
        )

        if p.flow > 0:
            fl = curl_flow(pos, self.t, p.flow_scale, self.seed_f)
            steer += p.flow * norm(fl)

        g = self.guide_at(self.t)
        to_g = g[None, :] - pos
        dg = np.linalg.norm(to_g, axis=1, keepdims=True)
        if p.attractor > 0:
            steer += p.attractor * norm(to_g) * np.clip(dg / 0.15, 0, 1)
        if p.orbit != 0:
            tang = np.stack([-to_g[:, 1], to_g[:, 0]], 1) * np.sign(p.orbit)
            radial = (p.orbit_radius - dg) * (-norm(to_g))
            steer += abs(p.orbit) * norm(tang) + 0.8 * abs(p.orbit) * radial

        if p.predator > 0:
            h = self.hunter_at(self.t)
            away = pos - h[None, :]
            dh = np.linalg.norm(away, axis=1, keepdims=True)
            flee = np.clip(1.0 - dh / p.predator_radius, 0, 1) ** 2
            # sidestep as well as flee, so the school splits and streams around
            side = np.stack([-away[:, 1], away[:, 0]], 1)
            sgn = np.sign(((vel * side).sum(1, keepdims=True)) + 1e-9)
            steer += p.predator * flee * (norm(away) + 0.6 * norm(side) * sgn)

        # soft boundary: push back inside the margins
        # look-ahead soft boundary: steer on the predicted position so fast
        # agents turn before reaching the edge, and never pile up against it
        if p.boundary and p.margin > 0:
            look = pos + vel * 1.2
            m = p.margin
            zone = m * 2.2
            bx = np.clip((m + zone - look[:, 0]) / zone, 0, None) ** 1.5 \
                - np.clip((look[:, 0] - (self.aspect - m - zone)) / zone, 0, None) ** 1.5
            by = np.clip((m + zone - look[:, 1]) / zone, 0, None) ** 1.5 \
                - np.clip((look[:, 1] - (1.0 - m - zone)) / zone, 0, None) ** 1.5
            steer += p.boundary * np.stack([bx, by], 1)

        steer = _limit(steer, p.max_force)

        # integrate, then limit turn rate and keep speed near cruise
        new_v = vel + steer * dt * cruise
        a0 = np.arctan2(vel[:, 1], vel[:, 0])
        a1 = np.arctan2(new_v[:, 1], new_v[:, 0])
        da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        mt = p.max_turn * dt
        da = np.clip(da, -mt, mt)
        sp = np.linalg.norm(new_v, axis=1)
        target = cruise[:, 0]
        sp = sp + (target - sp) * min(1.0, 2.5 * dt)
        sp = np.clip(sp, target * 0.55, target * 1.6)
        ang = a0 + da
        self.vel = np.stack([np.cos(ang), np.sin(ang)], 1) * sp[:, None]
        self.pos = pos + self.vel * dt
        # hard clamp far outside, just in case
        self.pos[:, 0] = np.clip(self.pos[:, 0], -0.06, self.aspect + 0.06)
        self.pos[:, 1] = np.clip(self.pos[:, 1], -0.06, 1.06)
        self.t += dt
        self.hist = np.roll(self.hist, 1, axis=0)
        self.hist[0] = self.pos

    def turn_rate(self) -> np.ndarray:
        """Signed curvature proxy from recent history (for banking)."""
        a = self.hist[0] - self.hist[2]
        b = self.hist[2] - self.hist[5]
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        dot = (a * b).sum(1)
        return np.arctan2(cross, dot)

    def warmup(self, steps: int, dt: float) -> None:
        for _ in range(steps):
            self.step(dt)

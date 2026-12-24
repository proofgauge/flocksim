"""Six curated wildlife presets."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from flocksim.boids import FlockParams


@dataclass(frozen=True)
class Preset:
    slug: str
    name: str
    tagline: str
    kind: str  # bird | koi | butterfly | firefly | gull | sardine
    count: int
    flock: FlockParams
    size: float  # creature body length, fraction of frame height
    flap_hz: float = 6.0
    guide: str = "none"  # path of the attractor / orbit centre
    hunter: str = "none"
    extra: dict = field(default_factory=dict)


def _fp(**kw) -> FlockParams:
    return FlockParams(**kw)


PRESETS: dict[str, Preset] = {
    "starling-murmuration": Preset(
        slug="starling-murmuration",
        name="Starling Murmuration",
        tagline="Hundreds of starlings sweeping in fluid twilight ribbons",
        kind="bird",
        count=420,
        size=0.026,
        flap_hz=9.0,
        guide="lissajous",
        flock=_fp(count=420, sep_radius=0.03, neigh_radius=0.085, separation=2.2,
                  alignment=1.5, cohesion=0.5, flow=0.9, flow_scale=2.6, attractor=0.6,
                  cruise=0.20, max_force=1.8, max_turn=5.0, margin=0.05, depth_spread=0.6),
    ),
    "koi-pond": Preset(
        slug="koi-pond",
        name="Koi Pond",
        tagline="Red, white and gold koi schooling in dark ink-blue water",
        kind="koi",
        count=12,
        size=0.20,
        flap_hz=1.6,
        guide="wander",
        flock=_fp(count=12, sep_radius=0.28, neigh_radius=0.42, fov_cos=-0.3, separation=3.0,
                  alignment=0.5, cohesion=0.2, flow=0.7, flow_scale=1.6, attractor=0.25,
                  cruise=0.075, max_force=1.0, max_turn=1.6, margin=0.12, depth_spread=0.3),
    ),
    "monarch-flutter": Preset(
        slug="monarch-flutter",
        name="Monarch Flutter",
        tagline="Monarch butterflies drifting through sunlit meadow air",
        kind="butterfly",
        count=26,
        size=0.085,
        flap_hz=7.0,
        guide="drift",
        flock=_fp(count=26, sep_radius=0.07, neigh_radius=0.2, separation=1.2,
                  alignment=0.25, cohesion=0.15, flow=1.2, flow_scale=1.8, attractor=0.2,
                  cruise=0.07, max_force=1.2, max_turn=2.2, margin=0.05, depth_spread=0.8),
    ),
    "firefly-meadow": Preset(
        slug="firefly-meadow",
        name="Firefly Meadow",
        tagline="Golden-green fireflies pulsing asynchronously over indigo dusk",
        kind="firefly",
        count=90,
        size=0.012,
        flap_hz=0.5,
        flock=_fp(count=90, sep_radius=0.03, neigh_radius=0.08, separation=0.8,
                  alignment=0.1, cohesion=0.05, flow=1.0, flow_scale=1.5,
                  cruise=0.035, max_force=0.8, max_turn=2.0, margin=0.03, depth_spread=0.9),
    ),
    "seabird-glide": Preset(
        slug="seabird-glide",
        name="Seabird Glide",
        tagline="Coastal gulls banking and soaring along ocean updrafts",
        kind="gull",
        count=22,
        size=0.11,
        flap_hz=2.2,
        guide="coast",
        flock=_fp(count=22, sep_radius=0.07, neigh_radius=0.25, separation=1.5,
                  alignment=1.1, cohesion=0.5, flow=0.5, flow_scale=1.4, attractor=0.35,
                  cruise=0.11, max_force=1.0, max_turn=1.8, margin=0.08, depth_spread=0.7),
    ),
    "deep-school": Preset(
        slug="deep-school",
        name="Deep School",
        tagline="A silvery sardine bait-ball swirling in blue-teal ocean rays",
        kind="sardine",
        count=560,
        size=0.046,
        flap_hz=4.0,
        guide="orbit-centre",
        hunter="circling",
        flock=_fp(count=520, sep_radius=0.014, neigh_radius=0.05, separation=1.6,
                  alignment=1.5, cohesion=1.0, flow=0.25, flow_scale=3.0, attractor=0.2,
                  orbit=1.8, orbit_radius=0.16, predator=1.6, predator_radius=0.12,
                  cruise=0.17, max_force=2.2, max_turn=6.0, margin=0.06, depth_spread=0.7),
    ),
}

ORDER = list(PRESETS)


def list_presets() -> list[str]:
    return list(ORDER)


def get_preset(slug: str) -> Preset:
    try:
        return PRESETS[slug]
    except KeyError:
        raise ValueError(
            f"unknown preset {slug!r}; choose from {', '.join(ORDER)}"
        ) from None


def with_overrides(p: Preset, count: int | None = None, cohesion: float | None = None,
                   alignment: float | None = None, speed: float | None = None) -> Preset:
    fp = p.flock
    changes = {}
    if count is not None:
        changes["count"] = int(count)
    if cohesion is not None:
        changes["cohesion"] = float(cohesion)
    if alignment is not None:
        changes["alignment"] = float(alignment)
    if speed is not None:
        changes["cruise"] = fp.cruise * float(speed)
    fp2 = replace(fp, **changes)
    return replace(p, flock=fp2, count=fp2.count)

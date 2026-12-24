"""flocksim: procedural animal and wildlife collective motion engine."""

from flocksim.boids import Flock, FlockParams
from flocksim.presets import PRESETS, Preset, list_presets
from flocksim.render import Scene, render_clip, render_still, simulate_frames

__version__ = "1.0.0"
__all__ = [
    "PRESETS",
    "Flock",
    "FlockParams",
    "Preset",
    "Scene",
    "list_presets",
    "render_clip",
    "render_still",
    "simulate_frames",
    "__version__",
]

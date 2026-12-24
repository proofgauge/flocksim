# flocksim

Procedural animal and wildlife collective motion engine. Vectorized NumPy boids
(separation, alignment, cohesion, plus attractor, predator, orbit and curl-flow
steering) drive articulated creatures: flapping starlings and gulls, sinuous koi
and sardines with trailing fins, monarchs with beating wings, and pulsing
fireflies with motion trails. Pure CPU Python, no GPU or ML models.

![flocksim demo](docs/demo.gif)

![Six wildlife presets](docs/proof-sheet.png)

## Install

```bash
pip install git+https://github.com/proofgauge/flocksim
```

Requires Python 3.11+, NumPy, Pillow, and `ffmpeg` on PATH for GIF/MP4 output.

## Quickstart

```bash
flocksim presets
flocksim render -p starling-murmuration -o murmuration.mp4 --duration 6 --loop
flocksim render -p koi-pond -o koi.png --resolution 1920x1080
flocksim render -p firefly-meadow -o fireflies.gif --resolution 640x360 --loop
flocksim sheet -o proof-sheet.png
flocksim studio
```

## Presets

| Preset | Scene |
| --- | --- |
| `starling-murmuration` | Hundreds of starlings sweeping in fluid twilight ribbons over a warm dusk sky |
| `koi-pond` | Red, white and gold koi schooling in dark ink-blue water with ripples and lily pads |
| `monarch-flutter` | Orange-and-black monarch butterflies drifting and flapping through sunlit meadow air |
| `firefly-meadow` | Golden-green fireflies pulsing asynchronously over deep indigo dusk |
| `seabird-glide` | Coastal gulls banking and soaring along ocean updrafts |
| `deep-school` | A silvery sardine school swirling in luminous blue-teal ocean rays |

## CLI reference

`flocksim render`

| Option | Default | Meaning |
| --- | --- | --- |
| `-p, --preset` | `starling-murmuration` | One of the six presets |
| `-o, --output` | `flocksim.mp4` | `.png`, `.jpg`, `.gif` or `.mp4` |
| `--count` | preset | Number of creatures (1-3000) |
| `--cohesion` | preset | Cohesion steering weight |
| `--alignment` | preset | Alignment steering weight |
| `--speed` | 1.0 | Cruise speed multiplier |
| `--seed` | 3 | Random seed |
| `--duration` | 4.0 | Clip length in seconds |
| `--fps` | 30 | Frames per second |
| `--resolution` | `1280x720` | `WIDTHxHEIGHT` (or `--width` / `--height`) |
| `--frame` | 40 | For PNG, which frame after warm-up to save |
| `--loop` | off | Crossfade clip ends into a seamless loop |
| `--supersample` | 2 | Antialiasing factor (1 = faster) |

`flocksim sheet [-o proof-sheet.png] [--panel-width 560] [--seed 3]` renders the 3x2 showcase.

`flocksim studio [--host 127.0.0.1] [--port 8765] [--no-browser]` starts the local web studio.

## Python API

```python
from PIL import Image
from flocksim import list_presets, render_clip, render_still, simulate_frames
from flocksim.media import write_clip

print(list_presets())

# One still frame (RGB uint8 array)
Image.fromarray(render_still("koi-pond", 1280, 720, seed=8, frame=60)).save("koi.png")

# Frames with flock overrides
frames = list(simulate_frames("deep-school", 1280, 720, seed=3, frames=90, count=700, speed=1.2))

# A seamless looping clip
write_clip(render_clip("monarch-flutter", 960, 540, seed=3, frames=96, fps=24, loop=True),
           "monarchs.gif", 24)
```

`simulate_frames` and `render_clip` accept `count`, `cohesion`, `alignment`, `speed` and `ss`.

## Studio

`flocksim studio` serves a local dark-mode web UI at `http://127.0.0.1:8765/`
(standard-library `http.server`; nothing leaves your machine). Pick a species
preset, move the count, cohesion and speed sliders, set a seed, and render a
looping live preview. Export PNG, GIF or MP4 from 640x360 up to 1920x1080,
including vertical and square formats.

## How it works

1. **Flocking.** Pairwise neighbour queries run as NumPy arrays. Each creature
   steers by Reynolds separation, alignment and cohesion inside a field of view,
   plus a divergence-free curl-flow field, moving attractors, orbit swirl around a
   guide, predator avoidance, and a look-ahead soft boundary.
2. **Articulation.** Birds and gulls flap with per-bird phase, wing-beat bursts
   and banking that foreshortens the inner wing. Fish bodies follow a
   distance-resampled centreline along their own path history, with a travelling
   lateral wave, pectoral fins and caudal fins. Butterflies open and close their
   wings with the wing beat.
3. **Light.** Fireflies pulse asynchronously with soft halos and fading trails.
   Koi shed expanding ripple rings, and gulls and butterflies cast soft shadows.
4. **Finish.** Creatures are drawn on a supersampled layer and downsampled with
   Lanczos filtering; clips can crossfade their ends for seamless loops.

## License

MIT

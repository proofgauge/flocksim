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

Requires Python 3.11+, NumPy, Pillow, and `ffmpeg` with libx264 on PATH for MP4 output. GIF uses Pillow.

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
| `--frame` | 40 | Zero-based frame after warm-up for a still image |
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

## Matching frames across interfaces

The first frame after warm-up has index 0. Use the same seed, dimensions, fps, supersampling and frame number when comparing outputs. For a still, the CLI and Studio default to 40, and Python's `render_still` defaults to 30. The CLI previously selected frame 1 for `--frame 2`. A local check of the following example went from 1,045 differing RGB components to zero.

```bash
flocksim render -p seabird-glide --count 7 --supersample 1 --resolution 128x72 --frame 2 -o gulls.png
```

```python
import numpy as np
from PIL import Image
from flocksim import simulate_frames

expected = list(simulate_frames("seabird-glide", 128, 72, seed=3, count=7, frames=3, ss=1))[2]
with Image.open("gulls.png") as actual:
    np.testing.assert_array_equal(actual, expected)
```

Repeated rendering at one instant leaves the firefly trail unchanged. All six still presets skip intermediate rasterisation. For example, `render_still("firefly-meadow", 320, 180, frame=24, count=35, warmup=.2)` makes one full render instead of 25. It still updates the glow history on each step. A pixel comparison against sequential rendering gives identical output.

Looping clips stream the tail and keep at most 32 MiB of raw head frames in memory before using a temporary file. Allow temporary space of `crossfade × width × height × 3` bytes for larger sequences. This budget covers the stored head only. Each render, blend and encoder has additional working memory. Still and clip writers expect nonempty RGB uint8 arrays. A failed frame cancels the whole clip even if a caller catches the exception inside the writer context.

Neighbour selection evaluates exact distances in bounded row blocks. The work still grows quadratically with count, but vector data is materialised only for nearby pairs in one block. For exact overlaps the two agents receive opposite directions along a deterministic axis. The tests compare the force components against an independent scalar implementation across block boundaries.

A successful clip replaces its output after encoding. MP4 pads odd dimensions by one pixel as needed. GIF preserves dimensions, assigns cumulative centisecond delays and uses temporary lossless images beside the destination. Allow disk space for the full sequence.

Run `python -m pytest -q tests/test_motion_contract.py` to check the frame and motion contracts.

## Studio

`flocksim studio` serves a local dark-mode web UI at `http://127.0.0.1:8765/`
(standard-library `http.server`; nothing leaves your machine). Pick a species
preset, move the count, cohesion and speed sliders, set a seed, and render a
looping live preview. Export PNG, GIF or MP4 from 640x360 up to 1920x1080,
including vertical and square formats. Invalid settings are reported separately from preview progress. The local export API accepts integer dimensions of 64–1920 pixels, 1–60 fps, PNG frame indices 0–720 and positive clip durations up to 12 seconds (at least two frames). Use JSON booleans for `loop`. Out-of-range values return a validation error instead of silently changing the export. Test these paths with `python -m pytest -q tests/test_streaming.py`.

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

### Check keyboard access and preview sizing

The check verifies form labels and confirms that the preview and controls fit at eight window widths, including 320 px.

Start Studio on the loopback interface. With Node.js, Playwright and its Chromium
browser installed for testing, run this command in another terminal from the
repository root, substituting the local URL printed by Studio.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `firefox` or `webkit` to run the same test with the
corresponding installed Playwright browser.

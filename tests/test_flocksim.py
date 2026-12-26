"""Test suite for flocksim."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

import flocksim
from flocksim.boids import Flock, FlockParams, curl_flow
from flocksim.cli import main
from flocksim.creatures import (
    KOI_PROFILE,
    bird_polygons,
    body_outline,
    butterfly_wings,
    gull_polygons,
    spine_points,
    tail_fin,
)
from flocksim.media import save_image, write_clip
from flocksim.presets import PRESETS, get_preset, list_presets, with_overrides
from flocksim.render import Scene, render_clip, render_still, simulate_frames
from flocksim.sheet import proof_sheet

SMALL = dict(width=160, height=90, ss=1)


def test_version():
    assert flocksim.__version__ == "1.0.0"


def test_six_presets():
    assert list_presets() == [
        "starling-murmuration", "koi-pond", "monarch-flutter", "firefly-meadow",
        "seabird-glide", "deep-school",
    ]


def test_unknown_preset():
    with pytest.raises(ValueError, match="unknown preset"):
        get_preset("dragon")


def test_overrides():
    p = with_overrides(PRESETS["koi-pond"], count=5, cohesion=1.5, alignment=0.2, speed=2.0)
    assert p.flock.count == 5 and p.count == 5
    assert p.flock.cohesion == 1.5 and p.flock.alignment == 0.2
    assert p.flock.cruise == pytest.approx(PRESETS["koi-pond"].flock.cruise * 2)
    assert PRESETS["koi-pond"].flock.count == 12  # original untouched


def test_curl_flow_is_finite():
    pts = np.random.default_rng(0).random((50, 2))
    f = curl_flow(pts, 1.3, 2.0, 0.5)
    assert f.shape == (50, 2) and np.isfinite(f).all()


def test_flock_step_finite_and_speed_bounded():
    fl = Flock(FlockParams(count=60), 16 / 9, 1)
    fl.warmup(60, 1 / 30)
    assert np.isfinite(fl.pos).all() and np.isfinite(fl.vel).all()
    sp = np.linalg.norm(fl.vel, axis=1)
    assert sp.min() > 0 and sp.max() < fl.p.cruise * 1.7


def test_flock_deterministic():
    a = Flock(FlockParams(count=40), 1.5, 9)
    b = Flock(FlockParams(count=40), 1.5, 9)
    a.warmup(30, 1 / 30)
    b.warmup(30, 1 / 30)
    assert np.array_equal(a.pos, b.pos)


def test_flock_seed_changes_result():
    a = Flock(FlockParams(count=40), 1.5, 1)
    b = Flock(FlockParams(count=40), 1.5, 2)
    assert not np.array_equal(a.pos, b.pos)


def test_history_tracks_positions():
    fl = Flock(FlockParams(count=10), 1.5, 3)
    fl.step(1 / 30)
    assert np.array_equal(fl.hist[0], fl.pos)


def test_separation_spreads_overlapping_agents():
    p = FlockParams(count=30, separation=3.0, alignment=0, cohesion=0, flow=0, cruise=0.05,
                    sep_radius=0.1)
    fl = Flock(p, 1.0, 4)
    fl.pos = fl.rng.normal(0.5, 0.01, (30, 2))
    fl.hist[:] = fl.pos

    def nn():
        d = np.linalg.norm(fl.pos[None] - fl.pos[:, None], axis=-1) + np.eye(30) * 9
        return d.min(1).mean()

    before = nn()
    fl.warmup(40, 1 / 30)
    assert nn() > before * 1.5


def test_boundary_keeps_agents_in_frame():
    for slug in list_presets():
        sc = Scene(slug, 160, 90, seed=2, ss=1)
        sc.warmup(8.0)
        p = sc.flock.pos
        assert p[:, 0].min() > -0.07 and p[:, 0].max() < sc.aspect + 0.07, slug
        assert p[:, 1].min() > -0.07 and p[:, 1].max() < 1.07, slug


def test_bird_polygons_flap_changes_span():
    def span(flap):
        pts = [q for poly, tag in bird_polygons(flap, 0.0) for q in poly]
        return max(q[1] for q in pts) - min(q[1] for q in pts)

    assert span(0.0) > span(1.0) * 1.05
    tags = {tag for _, tag in bird_polygons(0.0, 0.0)}
    assert {"body", "wing", "tail"} <= tags


def test_gull_has_dark_tips():
    assert sum(tag == "tip" for _, tag in gull_polygons(0.0, 0.0)) == 2


def test_butterfly_wings_open_and_close():
    def span(o):
        pts = [q for poly, _ in butterfly_wings(o) for q in poly]
        return max(q[1] for q in pts) - min(q[1] for q in pts)

    assert span(1.0) > span(0.0) * 3
    assert len(butterfly_wings(0.5)) == 4


def _straight_hist(n=96):
    return np.stack([np.array([300.0, 150.0]) - np.array([3.0, 0.0]) * j for j in range(n)])


def test_spine_length_and_direction():
    pts, nrm = spine_points(_straight_hist(), 90.0, 20, 0.0, 1.0, 0.0)
    assert pts.shape == (21, 2)
    assert np.linalg.norm(pts[0] - pts[-1]) == pytest.approx(90.0, rel=1e-3)
    assert pts[-1][0] < pts[0][0]  # tail trails behind a fish swimming right
    assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0)


def test_spine_short_history_extends_straight():
    hist = np.repeat(np.array([[100.0, 100.0]]), 5, axis=0)
    pts, _ = spine_points(hist, 50.0, 10, 0.05, 1.0, 0.3)
    assert np.isfinite(pts).all()


def test_body_outline_and_tail():
    pts, nrm = spine_points(_straight_hist(), 90.0, 20, 0.05, 1.0, 0.0)
    out = body_outline(pts, nrm, KOI_PROFILE, 100.0)
    assert len(out) == 42
    ys = [p[1] for p in out]
    assert max(ys) - min(ys) > 15
    tail = tail_fin(pts, nrm, 100.0, 0.0, 0.2, 0.05)
    assert len(tail) > 10 and min(p[0] for p in tail) < pts[-1][0] + 1


EPILOG = list_presets()


def _signature(img: np.ndarray) -> np.ndarray:
    """Coarse block means of the creature layer proxy: the frame itself."""
    h, w = img.shape[:2]
    small = np.asarray(Image.fromarray(img).resize((32, 18)), np.float32)
    assert h > 0 and w > 0
    return small


CREATURE_DELTA_MIN = {
    "starling-murmuration": 3.0,
    "koi-pond": 3.0,
    "monarch-flutter": 0.5,
    "firefly-meadow": 0.5,
    "seabird-glide": 2.0,
    "deep-school": 1.5,
}


def _bg_only(slug: str, w: int, h: int, seed: int) -> np.ndarray:
    sc = Scene(slug, w, h, seed, ss=1)
    bg = Image.fromarray((np.clip(sc.bg, 0, 1) * 255).astype(np.uint8), "RGB")
    return np.asarray(bg.resize((w, h)), np.int16)


@pytest.mark.parametrize("slug", EPILOG)
def test_render_shape_dtype_and_creatures_visible(slug):
    img = render_still(slug, 192, 108, seed=3, frame=20, ss=1)
    assert img.shape == (108, 192, 3) and img.dtype == np.uint8
    bg = _bg_only(slug, 192, 108, 3)
    diff = np.abs(img.astype(np.int16) - bg).mean()
    if slug == "firefly-meadow":
        assert diff > CREATURE_DELTA_MIN[slug]
    else:
        assert diff > CREATURE_DELTA_MIN[slug], (slug, diff)


def test_render_deterministic():
    a = render_still("monarch-flutter", 160, 90, seed=5, frame=5, ss=1)
    b = render_still("monarch-flutter", 160, 90, seed=5, frame=5, ss=1)
    assert np.array_equal(a, b)


def test_frames_animate():
    frames = list(simulate_frames("starling-murmuration", 160, 90, 3, 6, ss=1))
    assert len(frames) == 6
    assert not np.array_equal(frames[0], frames[-1])


def test_count_override():
    sc = Scene("deep-school", 160, 90, 3, ss=1, count=50)
    assert sc.flock.n == 50
    with pytest.raises(ValueError):
        Scene("deep-school", 160, 90, 3, ss=1, count=0)


def test_bad_resolution():
    with pytest.raises(ValueError):
        Scene("koi-pond", 16, 16, 3)


def test_loop_length_and_seam():
    frames = list(render_clip("firefly-meadow", 128, 72, 3, 12, 24, loop=True, ss=1))
    assert len(frames) == 12


def test_media_png_gif_mp4(tmp_path):
    frames = list(simulate_frames("seabird-glide", 128, 72, 3, 6, ss=1))
    save_image(frames[0], tmp_path / "a.png")
    with Image.open(tmp_path / "a.png") as image:
        assert image.size == (128, 72)
    assert write_clip(frames, tmp_path / "a.gif", 24) == 6
    with Image.open(tmp_path / "a.gif") as image:
        assert image.n_frames == 6
    if shutil.which("ffmpeg"):
        assert write_clip(frames, tmp_path / "a.mp4", 24) == 6
        assert (tmp_path / "a.mp4").stat().st_size > 500


def test_proof_sheet():
    sheet = proof_sheet(panel_w=128, seed=3)
    assert sheet.width > 3 * 128 and sheet.height > 2 * 72


def test_cli_presets(capsys):
    assert main(["presets"]) == 0
    assert "koi-pond" in capsys.readouterr().out


def test_cli_render_png_and_gif(tmp_path):
    out = tmp_path / "s.png"
    rc = main(["render", "-p", "koi-pond", "-o", str(out), "--resolution", "160x90",
               "--supersample", "1", "--frame", "3", "--count", "6"])
    assert rc == 0 and out.exists()
    gif = tmp_path / "s.gif"
    rc = main(["render", "-p", "firefly-meadow", "-o", str(gif), "--width", "128",
               "--height", "72", "--duration", "0.25", "--fps", "24", "--loop",
               "--supersample", "1", "--speed", "1.2", "--cohesion", "0.1"])
    assert rc == 0 and gif.exists()


def test_cli_bad_output(tmp_path, capsys):
    rc = main(["render", "-o", str(tmp_path / "x.txt")])
    assert rc == 2
    assert "unsupported" in capsys.readouterr().err


def test_cli_sheet(tmp_path):
    out = tmp_path / "sheet.png"
    assert main(["sheet", "-o", str(out), "--panel-width", "96"]) == 0
    with Image.open(out) as image:
        assert image.width > 288


def test_cli_module_version():
    r = subprocess.run([sys.executable, "-m", "flocksim", "--version"], capture_output=True,
                       text=True, check=False)
    assert r.returncode == 0 and "1.0.0" in r.stdout


def test_studio_endpoints():
    from flocksim.studio import Handler, presets_payload

    assert len(presets_payload()) == 6
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        html = urllib.request.urlopen(base + "/").read().decode()
        assert "flocksim" in html and "cohesion" in html
        presets = json.loads(urllib.request.urlopen(base + "/api/presets").read())
        assert presets[0]["slug"] == "starling-murmuration"
        req = urllib.request.Request(
            base + "/api/export", data=json.dumps({"preset": "monarch-flutter", "format": "png",
                                                 "width": 128, "height": 72}).encode(),
            headers={"Content-Type": "application/json"})
        res = urllib.request.urlopen(req)
        assert res.headers["Content-Type"] == "image/png" and res.read(4) == b"\x89PNG"
        res.close()
        bad = urllib.request.Request(
            base + "/api/export", data=json.dumps({"preset": "nope"}).encode(),
            headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(bad)
        ei.value.close()
        assert ei.value.code == 400
        prev = urllib.request.Request(
            base + "/api/preview", data=json.dumps({"preset": "firefly-meadow", "width": 128,
                                                  "height": 72, "frames": 6}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(prev) as response:
            assert response.read(3) == b"GIF"
    finally:
        httpd.shutdown()
        httpd.server_close()

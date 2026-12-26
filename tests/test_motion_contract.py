"""Neighbour rules, frame identity and encoded timing."""

import io

import numpy as np
import pytest
from PIL import Image, ImageSequence

from flocksim import PRESETS, render_still, simulate_frames
from flocksim.boids import Flock, FlockParams
from flocksim.cli import main
from flocksim.media import write_clip
from flocksim.render import Scene
from flocksim.studio import export_bytes


def test_block_neighbour_accumulation_against_scalar_reference():
    p = FlockParams(count=510, neigh_radius=0.13, sep_radius=0.08, fov_cos=0.2)
    f = Flock(p, 1.3, 123)
    sep, ali, coh = f._neighbour_forces()
    for i in (0, 1, 256, 257, 400, 509):
        seen = []
        push = np.zeros(2)
        heading = f.vel[i] / np.linalg.norm(f.vel[i])
        for j, position in enumerate(f.pos):
            if i == j:
                continue
            offset = position - f.pos[i]
            distance = np.linalg.norm(offset)
            direction = offset / distance
            if distance < p.neigh_radius and np.dot(direction, heading) > p.fov_cos:
                seen.append(j)
            if distance < p.sep_radius:
                push -= direction * (p.sep_radius - distance) / max(distance, 1e-4)
        np.testing.assert_allclose(sep[i], push, atol=1e-12)
        np.testing.assert_allclose(ali[i], f.vel[seen].mean(axis=0) - f.vel[i] if seen else 0, atol=1e-12)
        np.testing.assert_allclose(coh[i], f.pos[seen].mean(axis=0) - f.pos[i] if seen else 0, atol=1e-12)


def test_exact_collision_is_resolved_without_random_jitter():
    def collide():
        f = Flock(FlockParams(count=2, alignment=0, cohesion=0, flow=0, boundary=0), 1, 3)
        f.pos[:] = 0.5
        f.vel[:] = [0.1, 0]
        f.trait[:] = 0.5
        sep = f._neighbour_forces()[0]
        np.testing.assert_array_equal(sep[0], -sep[1])
        f.step(1 / 30)
        return f.pos

    a = collide()
    np.testing.assert_array_equal(a, collide())
    assert np.linalg.norm(a[0] - a[1]) > 1e-5


def test_documented_maximum_and_disabled_radii():
    f = Flock(FlockParams(count=3000, margin=0, sep_radius=0, neigh_radius=0), 1.5, 2)
    with np.errstate(all="raise"):
        f.step(1 / 30)
    assert np.isfinite(f.pos).all()
    assert all(p.count == p.flock.count for p in PRESETS.values())


@pytest.mark.parametrize("dt", [-1, 0, np.nan, np.inf])
def test_invalid_step_never_mutates_state(dt):
    f = Flock(FlockParams(count=3), 1, 3)
    initial = f.pos.copy()
    with pytest.raises(ValueError):
        f.step(dt)
    np.testing.assert_array_equal(f.pos, initial)
    assert f.t == 0


@pytest.mark.parametrize("name", list(PRESETS))
def test_zero_based_still_matches_stream(name):
    opts = dict(width=128, height=72, count=6, warmup=0.2, ss=1, seed=9)
    still = render_still(name, frame=2, **opts)
    expected = list(simulate_frames(name, frames=3, **opts))[2]
    np.testing.assert_array_equal(still, expected)


def test_firefly_render_twice_does_not_change_the_next_frame():
    a = Scene("firefly-meadow", 128, 72, 3, ss=1)
    b = Scene("firefly-meadow", 128, 72, 3, ss=1)
    first = a.render()
    np.testing.assert_array_equal(a.render(), first)
    np.testing.assert_array_equal(b.render(), first)
    a.step(1 / 30)
    b.step(1 / 30)
    np.testing.assert_array_equal(a.render(), b.render())


def test_cli_api_and_studio_use_the_same_index(tmp_path):
    path = tmp_path / "bird.png"
    assert main(["render", "-p", "seabird-glide", "--frame", "2", "--count", "7",
                 "--resolution", "128x72", "-o", str(path)]) == 0
    actual = render_still("seabird-glide", 128, 72, seed=3, frame=2, count=7)
    png, *_ = export_bytes(dict(preset="seabird-glide", format="png", width=128, height=72, frame=2, count=7))
    with Image.open(path) as cli, Image.open(io.BytesIO(png)) as studio:
        np.testing.assert_array_equal(cli, actual)
        np.testing.assert_array_equal(studio, actual)


def test_gif_timing_dimensions_and_failure_recovery(tmp_path):
    path = tmp_path / "loop.gif"
    f = np.full((55, 97, 3), 120, np.uint8)
    write_clip([f] * 30, path, 30)
    with Image.open(path) as gif:
        assert gif.size == (97, 55)
        assert gif.n_frames == 30 and gif.info["loop"] == 0
        assert sum(frame.info["duration"] for frame in ImageSequence.Iterator(gif)) == 1000
    original = path.read_bytes()
    with pytest.raises(ValueError):
        write_clip([f, f[:-1]], path, 30)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]

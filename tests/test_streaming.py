"""Rendering, memory use and failure paths for file and Studio exports."""

import io
from types import SimpleNamespace

import numpy as np
import pytest

from flocksim import render, studio
from flocksim.media import ClipWriter, save_image


@pytest.mark.parametrize("ss", [1, 2, 3])
def test_firefly_still_has_full_trails_with_one_raster(monkeypatch, ss):
    options = dict(ss=ss, count=9, warmup=0.2, seed=4, fps=12)
    expected = list(render.simulate_frames("firefly-meadow", 101, 71, frames=9, **options))[-1]
    calls = []
    original = render.Scene.render

    def counted(scene):
        calls.append(scene.t)
        return original(scene)

    monkeypatch.setattr(render.Scene, "render", counted)
    actual = render.render_still("firefly-meadow", 101, 71, frame=8, **options)
    assert len(calls) == 1
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("budget", [1, 10_000_000])
def test_loop_yields_tail_progressively(monkeypatch, budget):
    produced = []

    def frames(*args):
        for index in range(8):
            produced.append(index)
            yield np.full((35, 33, 3), 10 * index, np.uint8)[:, ::-1]

    monkeypatch.setattr(render, "simulate_frames", frames)
    monkeypatch.setattr(render, "_CROSSFADE_BYTES", budget)
    result = render.render_clip("firefly-meadow", 33, 35, frames=5, loop=True, crossfade=3)
    assert [next(result)[0, 0, 0] for _ in range(3)] == [30, 40, 38]
    assert produced == list(range(6))
    assert [a[0, 0, 0] for a in result] == [35, 33]


@pytest.mark.parametrize("params", [dict(crossfade=0), dict(frames=0), dict(fps=np.nan)])
def test_invalid_loop(params):
    with pytest.raises(ValueError):
        next(render.render_clip("firefly-meadow", 64, 64, loop=True, **params))


def test_bad_frame_cancels_clip_even_if_caught_inside_context(tmp_path):
    path = tmp_path / "old.gif"
    path.write_bytes(b"original")
    frame = np.zeros((64, 64, 3), np.uint8)
    with ClipWriter(path, 64, 64, 24) as writer:
        writer.write(frame)
        with pytest.raises(ValueError):
            writer.write(frame[:-1])
        with pytest.raises(RuntimeError):
            writer.write(frame)
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("bad", [np.ones((8, 8, 3)), np.zeros((8, 8, 4), np.uint8),
                                  np.ma.array(np.zeros((8, 8, 3), np.uint8), mask=True)])
def test_still_rejects_lossy_coercions(tmp_path, bad):
    path = tmp_path / "old.png"
    path.write_bytes(b"original")
    with pytest.raises(ValueError):
        save_image(bad, path)
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("request_data", [
    [], dict(count=True), dict(cohesion=np.nan), dict(speed=np.inf), dict(width=1),
    dict(format="png", frame=721), dict(seed=5.1), dict(fps=0), dict(duration=0),
    dict(duration=15), dict(loop="false"), dict(height=80.5), dict(preset=[]),
])
def test_studio_does_not_render_a_different_request(request_data):
    with pytest.raises(ValueError):
        studio.export_bytes(request_data)


@pytest.mark.parametrize("length", [-1, 3, studio.MAX_BODY + 1])
def test_studio_body_length(length):
    handler = SimpleNamespace(headers={"Content-Length": length}, rfile=io.BytesIO(b"{}"))
    with pytest.raises(ValueError):
        studio.Handler._json_body(handler)

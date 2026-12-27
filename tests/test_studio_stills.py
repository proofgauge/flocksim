"""Check the Studio request, the full-size still and the download separately."""

import io
import shutil
import subprocess

import pytest
from PIL import Image

from flocksim.cli import main
from flocksim.studio import INDEX_HTML, export_bytes


@pytest.mark.parametrize(("seed", "frame"), [("9007199254740993", 7), ("-9", 0)])
def test_studio_decimal_seed_and_cli_render_the_same_pixels(tmp_path, seed, frame):
    path = tmp_path / "still.png"
    assert (
        main(
            [
                "render",
                "-p",
                "starling-murmuration",
                "--count",
                "5",
                "--resolution",
                "128x72",
                "--seed",
                seed,
                "--frame",
                str(frame),
                "-o",
                str(path),
            ]
        )
        == 0
    )
    image, mime, filename = export_bytes(
        {
            "preset": "starling-murmuration",
            "format": "png",
            "width": 128,
            "height": 72,
            "seed": seed,
            "count": 5,
            "frame": frame,
            "fps": 30,
        }
    )
    assert mime == "image/png" and filename == "flocksim-starling-murmuration.png"
    with Image.open(path) as cli, Image.open(io.BytesIO(image)) as studio:
        assert cli.mode == studio.mode == "RGB"
        assert cli.size == studio.size == (128, 72)
        assert cli.tobytes() == studio.tobytes()


@pytest.mark.parametrize(
    "settings",
    [
        {"frame": -1},
        {"frame": "2.8"},
        {"frame": 721},
        {"frame": False},
        {"seed": "1.5"},
        {"seed": ""},
        {"seed": None},
    ],
)
def test_invalid_stills_are_rejected(settings):
    with pytest.raises(ValueError):
        export_bytes({"format": "png", "width": 64, "height": 64, **settings})


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is needed for the Studio script")
def test_browser_still_selection_and_pending_exports():
    script = INDEX_HTML.split("<script>", 1)[1].split("</script>", 1)[0]
    assert script.rstrip().endswith("boot();")
    # Supply a controlled transport and a small DOM. No network or rendering is involved.
    program = (
        r"""
const assert = require("node:assert/strict");
const fields = {
  seed:"9007199254740993", count:"5", speed:"1", cohesion:"0.5", duration:"4",
  size:"128x72", frame:"7", view:"", status:"", result:""
};
for (const [id,value] of Object.entries(fields)) {
  fields[id] = {
    value, src:"", setAttribute(k,v){this[k]=v}, removeAttribute(k){delete this[k]}
  };
}
let download, calls = [], pending = [];
const document = {
  getElementById:id=>fields[id], querySelectorAll:()=>[],
  createElement:()=>({click(){download=this.href}})
};
const Image = class { async decode(){} };
const URL = {createObjectURL:value=>"blob:"+value, revokeObjectURL(){}};
const setTimeout = f=>f();
const fetch = (path,req) => {
  calls.push([path, JSON.parse(req.body)]);
  return new Promise((resolve,reject) => pending.push({
    send: value=>resolve({ok:true,blob:async()=>value}), reject
  }));
};
"""
        + script.rsplit("boot();", 1)[0]
        + r"""
(async () => {
  const selection = vals("png");
  assert.equal(selection.seed,"9007199254740993");
  assert.equal(selection.frame,7);
  assert.equal(selection.width,128);
  assert.equal(vals("loop").width,480);
  fields.duration.value = "";
  assert.throws(()=>vals("mp4"));
  assert.deepEqual(vals("png"),selection);
  const still = preview("png");
  const save = exportFmt("png");
  assert.equal(calls.length,1);
  assert.deepEqual(calls[0],["/api/export",selection]);
  pending.shift().send("first");
  await Promise.all([still, save]);
  assert.equal(download,"blob:first");
  assert.equal(fields.view.src,download);
  await exportFmt("png");
  assert.equal(calls.length,1);

  fields.frame.value = "8";
  markChanged();
  const stale = preview("png");
  fields.frame.value = "9";
  markChanged();
  pending.shift().send("late");
  await stale;
  assert.notEqual(fields.view.src,"blob:late");
  assert.match(fields.status.textContent,/changed/);
  const bad = preview("png");
  pending.shift().reject(new Error("renderer busy"));
  await bad;
  assert.match(fields.status.textContent,/renderer busy/);
  const retry = preview("png");
  pending.shift().send("fresh");
  await retry;
  assert.equal(calls.at(-1)[1].frame,9);
  assert.equal(fields.view.src,"blob:fresh");
  assert.ok(!("data-stale" in fields.view));

  for (const seed of ["", " ", "1.1", "2e4", "no"]) {
    fields.seed.value = seed;
    assert.throws(()=>vals("png"));
    assert.throws(()=>vals("loop"));
  }
  fields.seed.value = "-7";
  assert.equal(vals("loop").seed,"-7");
  for (const index of ["", "2.5", "-1", "721"]) {
    fields.frame.value = index;
    assert.throws(()=>vals("png"));
  }
  fields.frame.value = "720";
  assert.equal(vals("png").frame,720);
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    )
    subprocess.run(["node"], input=program, text=True, check=True, timeout=45)

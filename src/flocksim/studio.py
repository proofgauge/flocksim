"""Local dark-mode web studio served by the standard library."""

from __future__ import annotations

import json
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from flocksim import __version__
from flocksim.media import write_clip
from flocksim.presets import PRESETS, list_presets
from flocksim.render import render_clip, render_still

MAX_BODY = 64 * 1024
_render_lock = threading.Lock()


def presets_payload() -> list[dict]:
    out = []
    for slug in list_presets():
        p = PRESETS[slug]
        out.append({
            "slug": slug,
            "name": p.name,
            "tagline": p.tagline,
            "kind": p.kind,
            "count": p.flock.count,
            "cohesion": p.flock.cohesion,
            "speed": 1.0,
        })
    return out


def _integer(req, key, default, low=None, high=None):
    value = req.get(key, default)
    if isinstance(value, str):
        value = int(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if type(value) is not int:
        raise ValueError(f"{key} must be an integer")
    if low is not None and not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}")
    return value


def _number(req, key, default, low, high):
    value = req.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (float, int, str)):
        raise ValueError(f"{key} must be numeric")
    if isinstance(value, str):
        value = float(value)
    if not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}")
    return float(value)


def _params(req: dict) -> tuple[str, int, dict]:
    if not isinstance(req, dict):
        raise ValueError("expected a JSON object")
    preset = req.get("preset", "starling-murmuration")
    if not isinstance(preset, str) or preset not in PRESETS:
        raise ValueError(f"unknown preset: {preset}")
    seed = _integer(req, "seed", 3)
    kw: dict = {}
    if req.get("count") is not None:
        kw["count"] = _integer(req, "count", None, 1, 3000)
    if req.get("cohesion") is not None:
        kw["cohesion"] = _number(req, "cohesion", None, 0.0, 4.0)
    if req.get("speed") is not None:
        kw["speed"] = _number(req, "speed", None, 0.1, 3.0)
    return preset, seed, kw


def preview_gif(req: dict) -> bytes:
    preset, seed, kw = _params(req)
    w = _integer(req, "width", 480, 64, 640)
    h = _integer(req, "height", 270, 64, 640)
    n = _integer(req, "frames", 36, 6, 90)
    with _render_lock:
        frames = render_clip(preset, w, h, seed, n, 24, loop=True, ss=1, warmup=3.0, **kw)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "preview.gif"
            write_clip(frames, path, 24)
            return path.read_bytes()


def export_bytes(req: dict) -> tuple[bytes, str, str]:
    preset, seed, kw = _params(req)
    fmt = str(req.get("format", "mp4")).lower()
    if fmt not in ("png", "gif", "mp4"):
        raise ValueError("format must be png, gif or mp4")
    w = _integer(req, "width", 1280, 64, 1920)
    h = _integer(req, "height", 720, 64, 1920)
    fps = _integer(req, "fps", 30, 1, 60)
    if fmt != "png":
        duration = _number(req, "duration", 4.0, 0, 12)
        if duration <= 0:
            raise ValueError("duration must be positive")
        loop = req.get("loop", fmt == "gif")
        if not isinstance(loop, bool):
            raise ValueError("loop must be a boolean")
    with _render_lock, tempfile.TemporaryDirectory() as td:
        path = Path(td) / f"flocksim.{fmt}"
        if fmt == "png":
            index = _integer(req, "frame", 40, 0, 720)
            frame = render_still(preset, w, h, seed, index, fps=fps, **kw)
            Image.fromarray(np.asarray(frame), "RGB").save(path, "PNG")
            return path.read_bytes(), "image/png", f"flocksim-{preset}.png"
        n = max(2, round(duration * fps))
        frames = render_clip(preset, w, h, seed, n, fps, loop=loop, **kw)
        write_clip(frames, path, fps)
        ctype = "image/gif" if fmt == "gif" else "video/mp4"
        return path.read_bytes(), ctype, f"flocksim-{preset}.{fmt}"


class Handler(BaseHTTPRequestHandler):
    server_version = "flocksim/" + __version__

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 <= n <= MAX_BODY:
            raise ValueError("request too large")
        data = self.rfile.read(n)
        if len(data) != n:
            raise ValueError("incomplete request")
        return json.loads(data or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/presets":
            self._send(200, json.dumps(presets_payload()).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        try:
            req = self._json_body()
            if self.path == "/api/preview":
                self._send(200, preview_gif(req), "image/gif")
            elif self.path == "/api/export":
                body, ctype, name = export_bytes(req)
                self._send(200, body, ctype,
                           {"Content-Disposition": f'attachment; filename="{name}"'})
            else:
                self._send(404, b"not found", "text/plain")
        except (ValueError, KeyError, TypeError, RuntimeError, OverflowError) as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"flocksim studio at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


INDEX_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>flocksim studio</title>
<style>
  :root { --bg:#070a12; --panel:#0f1422; --line:#222b40; --ink:#eef0ea; --muted:#8f99b0; --accent:#e8b05c; }
  * { box-sizing: border-box; }
  body { margin:0; background: radial-gradient(1200px 520px at 50% -10%, #16213f 0%, var(--bg) 60%);
         color: var(--ink); font: 15px/1.45 "Segoe UI", system-ui, sans-serif; }
  header { display:flex; align-items:baseline; gap:14px; padding:22px 28px 8px; }
  header h1 { margin:0; font-size:26px; letter-spacing:.2px; }
  header span { color: var(--muted); }
  main { display:grid; grid-template-columns: 330px 1fr; gap:22px; padding: 12px 28px 32px; }
  .card { background: var(--panel); border:1px solid var(--line); border-radius:16px; padding:18px; }
  label, #preset-title { display:block; color: var(--muted); font-size:12px; letter-spacing:.08em; text-transform:uppercase; margin: 14px 0 6px; }
  select, input[type=number] { width:100%; background:#0a0e18; color:var(--ink); border:1px solid var(--line);
         border-radius:10px; padding:9px 10px; }
  input[type=range] { width:100%; accent-color: var(--accent); }
  .presets { display:grid; gap:8px; }
  .preset { text-align:left; background:#0b0f1a; color:var(--ink); border:1px solid var(--line); border-radius:12px;
            padding:10px 12px; cursor:pointer; }
  .preset small { display:block; color:var(--muted); margin-top:2px; }
  .preset.active { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }
  .stage { display:flex; flex-direction:column; align-items:center; gap:14px; }
  .stage img { width:100%; max-width: 960px; aspect-ratio: 16/9; object-fit: contain; border-radius: 14px;
               border:1px solid var(--line); background:#000; }
  .actions { display:flex; gap:10px; flex-wrap:wrap; justify-content:center; }
  button.act { background: var(--accent); color:#1a1206; border:0; border-radius:999px; padding:10px 16px;
               font-weight:650; cursor:pointer; }
  button.ghost { background: transparent; color: var(--ink); border:1px solid var(--line); }
  #status { color: var(--muted); min-height: 1.2em; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }

:root { color-scheme: dark; }
input:focus-visible, select:focus-visible, textarea:focus-visible,
button:focus-visible, a:focus-visible {
  outline: 3px solid #88dbff;
  outline-offset: 2px;
}
@media (forced-colors: active) {
  :focus-visible { outline-color: Highlight; }
}
</style>
</head>
<body>
<header><h1>flocksim</h1><span>studio &middot; wildlife collective motion</span></header>
<main>
  <section class="card">
    <div id="preset-title">Species preset</div>
    <div class="presets" id="presets" role="group" aria-labelledby="preset-title"></div>
    <label for="seed">Seed</label>
    <input type="number" id="seed" value="3">
    <label for="count">Count <span id="cv"></span></label>
    <input type="range" id="count" min="1" max="3000" step="1">
    <label for="cohesion">Cohesion <span id="hv"></span></label>
    <input type="range" id="cohesion" min="0" max="3" step="0.05">
    <label for="speed">Speed <span id="sv"></span></label>
    <input type="range" id="speed" min="0.25" max="2.5" step="0.05" value="1">
    <label for="size">Export size</label>
    <select id="size">
      <option value="640x360">640 &times; 360</option>
      <option value="1280x720" selected>1280 &times; 720</option>
      <option value="1920x1080">1920 &times; 1080</option>
      <option value="720x1280">720 &times; 1280 (vertical)</option>
      <option value="1080x1080">1080 &times; 1080 (square)</option>
    </select>
    <label for="duration">Export duration (s)</label>
    <input type="number" id="duration" value="4" min="1" max="12" step="0.5">
  </section>
  <section class="card stage">
    <img id="view" alt="preview">
    <div id="status" role="status">Pick a preset to render a looping preview.</div>
    <div id="result" role="status"></div>
    <div class="actions">
      <button class="act" id="preview">Render preview</button>
      <button class="act ghost" data-fmt="png">Export PNG</button>
      <button class="act ghost" data-fmt="gif">Export GIF</button>
      <button class="act ghost" data-fmt="mp4">Export MP4</button>
    </div>
  </section>
</main>
<script>
let presets = [], current = "starling-murmuration", busy = false, queued = false;
const el = (id) => document.getElementById(id);
function vals() {
  const [w, h] = el("size").value.split("x").map(Number);
  return {
    preset: current, seed: Number(el("seed").value),
    count: Number(el("count").value), cohesion: Number(el("cohesion").value),
    speed: Number(el("speed").value),
    width: w, height: h, duration: Number(el("duration").value), fps: 30
  };
}
function syncLabels() {
  el("cv").textContent = el("count").value;
  el("hv").textContent = Number(el("cohesion").value).toFixed(2);
  el("sv").textContent = Number(el("speed").value).toFixed(2) + "x";
}
function selectPreset(slug) {
  current = slug;
  const p = presets.find(x => x.slug === slug);
  el("count").value = p.count;
  el("cohesion").value = p.cohesion;
  el("speed").value = 1;
  syncLabels();
  document.querySelectorAll(".preset").forEach(b => b.classList.toggle("active", b.dataset.slug === slug));
  preview();
}
async function preview() {
  if (busy) { queued = true; return; }
  busy = true;
  el("status").textContent = "Simulating flock…";
  try {
    const body = vals();
    const scale = 480 / Math.max(body.width, body.height);
    body.width = Math.round(body.width * scale);
    body.height = Math.round(body.height * scale);
    const res = await fetch("/api/preview", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
    if (!res.ok) throw new Error((await res.json()).error);
    const blob = await res.blob();
    if (queued) return;
    const prior = el("view").src;
    el("view").src = URL.createObjectURL(blob);
    if (prior.startsWith("blob:")) URL.revokeObjectURL(prior);
    el("status").textContent = current + " · looping preview";
  } catch (e) {
    el("status").textContent = "Preview failed. " + e.message;
  } finally {
    busy = false;
    if (queued) { queued = false; preview(); }
  }
}
async function exportFmt(fmt) {
  el("result").textContent = "Exporting " + fmt.toUpperCase() + "…";
  const buttons = document.querySelectorAll("button[data-fmt]");
  buttons.forEach(button => button.disabled = true);
  try {
    const body = vals(); body.format = fmt;
    const res = await fetch("/api/export", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
    if (!res.ok) throw new Error((await res.json()).error);
    const blob = await res.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "flocksim-" + body.preset + "." + fmt;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    el("result").textContent = "Saved " + a.download;
  } catch (e) {
    el("result").textContent = "Export failed. " + e.message;
  } finally {
    buttons.forEach(button => button.disabled = false);
  }
}
async function boot() {
  presets = await (await fetch("/api/presets")).json();
  const box = el("presets");
  presets.forEach(p => {
    const b = document.createElement("button");
    b.className = "preset"; b.dataset.slug = p.slug;
    const t = document.createElement("b"); t.textContent = p.name;
    const s = document.createElement("small"); s.textContent = p.tagline;
    b.append(t, s);
    b.onclick = () => selectPreset(p.slug);
    box.append(b);
  });
  ["count","cohesion","speed"].forEach(id => el(id).oninput = syncLabels);
  el("size").onchange = preview;
  el("preview").onclick = preview;
  document.querySelectorAll("[data-fmt]").forEach(b => b.onclick = () => exportFmt(b.dataset.fmt));
  selectPreset(current);
}
boot();
</script>
</body>
</html>
'''

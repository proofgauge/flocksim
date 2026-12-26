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


def _params(req: dict) -> tuple[str, int, dict]:
    preset = req.get("preset", "starling-murmuration")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset: {preset}")
    seed = int(req.get("seed", 3))
    kw: dict = {}
    if req.get("count") is not None:
        c = int(req["count"])
        if not 1 <= c <= 3000:
            raise ValueError("count must be between 1 and 3000")
        kw["count"] = c
    if req.get("cohesion") is not None:
        kw["cohesion"] = max(0.0, min(float(req["cohesion"]), 4.0))
    if req.get("speed") is not None:
        kw["speed"] = max(0.1, min(float(req["speed"]), 3.0))
    return preset, seed, kw


def preview_gif(req: dict) -> bytes:
    preset, seed, kw = _params(req)
    w = max(64, min(int(req.get("width", 480)), 640))
    h = max(64, min(int(req.get("height", 270)), 640))
    n = max(6, min(int(req.get("frames", 36)), 90))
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
    w = max(64, min(int(req.get("width", 1280)), 1920))
    h = max(64, min(int(req.get("height", 720)), 1920))
    fps = max(1, min(int(req.get("fps", 30)), 60))
    duration = float(req.get("duration", 4.0))
    with _render_lock, tempfile.TemporaryDirectory() as td:
        path = Path(td) / f"flocksim.{fmt}"
        if fmt == "png":
            frame = render_still(preset, w, h, seed, int(req.get("frame", 40)), fps=fps, **kw)
            Image.fromarray(np.asarray(frame), "RGB").save(path, "PNG")
            return path.read_bytes(), "image/png", f"flocksim-{preset}.png"
        n = max(2, min(int(round(duration * fps)), fps * 12))
        frames = render_clip(preset, w, h, seed, n, fps, loop=bool(req.get("loop", fmt == "gif")),
                             **kw)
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
        if n > MAX_BODY:
            raise ValueError("request too large")
        return json.loads(self.rfile.read(n) or b"{}")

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
        except (ValueError, KeyError, TypeError, RuntimeError, json.JSONDecodeError) as exc:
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
  label { display:block; color: var(--muted); font-size:12px; letter-spacing:.08em; text-transform:uppercase; margin: 14px 0 6px; }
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
</style>
</head>
<body>
<header><h1>flocksim</h1><span>studio &middot; wildlife collective motion</span></header>
<main>
  <section class="card">
    <label>Species preset</label>
    <div class="presets" id="presets"></div>
    <label>Seed</label>
    <input type="number" id="seed" value="3">
    <label>Count <span id="cv"></span></label>
    <input type="range" id="count" min="1" max="3000" step="1">
    <label>Cohesion <span id="hv"></span></label>
    <input type="range" id="cohesion" min="0" max="3" step="0.05">
    <label>Speed <span id="sv"></span></label>
    <input type="range" id="speed" min="0.25" max="2.5" step="0.05" value="1">
    <label>Export size</label>
    <select id="size">
      <option value="640x360">640 &times; 360</option>
      <option value="1280x720" selected>1280 &times; 720</option>
      <option value="1920x1080">1920 &times; 1080</option>
      <option value="720x1280">720 &times; 1280 (vertical)</option>
      <option value="1080x1080">1080 &times; 1080 (square)</option>
    </select>
    <label>Export duration (s)</label>
    <input type="number" id="duration" value="4" min="1" max="12" step="0.5">
  </section>
  <section class="card stage">
    <img id="view" alt="preview">
    <div id="status">Pick a preset to render a looping preview.</div>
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
    if (!res.ok) { el("status").textContent = "Preview failed"; return; }
    const blob = await res.blob();
    if (queued) return;
    const prior = el("view").src;
    el("view").src = URL.createObjectURL(blob);
    if (prior.startsWith("blob:")) URL.revokeObjectURL(prior);
    el("status").textContent = current + " · looping preview";
  } finally {
    busy = false;
    if (queued) { queued = false; preview(); }
  }
}
async function exportFmt(fmt) {
  el("status").textContent = "Exporting " + fmt.toUpperCase() + "…";
  const body = vals(); body.format = fmt;
  const res = await fetch("/api/export", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
  if (!res.ok) { el("status").textContent = "Export failed"; return; }
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "flocksim-" + body.preset + "." + fmt;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  el("status").textContent = "Saved " + a.download;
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

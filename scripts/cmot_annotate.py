#!/usr/bin/env python
"""Generate a self-contained browser annotator for a CMOT reference frame.

    python scripts/cmot_annotate.py --sequence 0001 --time 5
    python scripts/cmot_annotate.py --sequence 0061 --time 5

Writes ``annotations/cmot_<id>_annotate.html``. Open that file in a browser,
draw the calibration rectangle, road/walkable polygons, vehicle ground quads,
and the robot route, then download the JSON and place it in
``configs/cmot/<id>_annotations.json``.

The page embeds the frame, so it works offline and needs no server. The JSON is
in original image-pixel coordinates.
"""

from __future__ import annotations

import argparse
import base64
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEMPLATE = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>CMOT annotate __SEQ__</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 14px; background:#16181d; color:#e8e8e8; }
  h3 { margin: 0 0 8px 0; }
  #bar { position: sticky; top: 0; background:#16181d; padding: 8px 0; z-index: 10; }
  button { margin: 2px; padding: 6px 10px; background:#2a2f38; color:#eee; border:1px solid #4a505a; border-radius:4px; cursor:pointer; }
  button:hover { background:#3a404a; }
  button.active { background:#39d98a; color:#111; border-color:#39d98a; }
  #canvas { border:1px solid #444; cursor:crosshair; max-width:100%; display:block; }
  #status { margin:8px 0; color:#ffd166; min-height:1.2em; }
  #out { background:#0b0d10; color:#7ee787; padding:10px; max-height:220px; overflow:auto; font-size:12px; }
  .hint { color:#9aa4b2; font-size:13px; margin:6px 0; }
  .row { display:flex; flex-wrap:wrap; gap:4px; align-items:center; }
</style>
</head>
<body>
<h3>CMOT __SEQ__ &mdash; frame at __TIME__ s</h3>
<div class="hint">
  Calibration rectangle: use a <b>large road segment</b>, not a single vehicle. Click four ground
  corners (top-left, top-right, bottom-right, bottom-left) then enter its real width/height.
  Vehicle quad: click the four <b>ground-contact points</b> (wheel contact patches), not the top
  corners of the body, then enter the track id and class.
  Polygons/routes: click vertices, then press <b>Finish</b>.
</div>
<div id="bar" class="row">
  <button data-mode="calib">Calibration rectangle</button>
  <button data-mode="road">Road polygon</button>
  <button data-mode="walkable">Walkable polygon</button>
  <button data-mode="vehicle">Vehicle ground quad</button>
  <button data-mode="route">Robot route</button>
  <button id="finish">Finish</button>
  <button id="undo">Undo point</button>
  <button id="clear">Clear current</button>
  <button id="download">Download JSON</button>
  <label style="margin-left:8px;color:#9aa4b2;font-size:13px;">
    Load existing: <input type="file" id="load" accept=".json" style="color:#eee;">
  </label>
</div>
<div id="status"></div>
<canvas id="canvas"></canvas>
<pre id="out"></pre>
<script>
const IMG_W = __W__, IMG_H = __H__, SEQ = "__SEQ__", FRAME_TIME = __TIME__;
const IMAGE_SRC = "data:image/png;base64,__IMAGE__";
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const statusEl = document.getElementById('status');
const outEl = document.getElementById('out');
const img = new Image();

let mode = null, current = [];
let road = [], walkable = [], vehicles = [], route = [], calibration = null;

const DISPLAY_W = Math.min(1400, IMG_W);
const scale = DISPLAY_W / IMG_W;
canvas.width = Math.round(IMG_W * scale);
canvas.height = Math.round(IMG_H * scale);

function setStatus(text) { statusEl.textContent = text; }
function refresh() {
  outEl.textContent = JSON.stringify({
    sequence: SEQ, frame_time_s: FRAME_TIME, image_size: [IMG_W, IMG_H],
    calibration, road_polygons: road, walkable_polygons: walkable,
    vehicles, route
  }, null, 2);
}
function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  const X = p => p[0] * scale, Y = p => p[1] * scale;
  function polyline(points, color, close, width, dash) {
    if (!points.length) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width || 2;
    ctx.setLineDash(dash || []);
    ctx.beginPath();
    points.forEach((p, i) => i ? ctx.lineTo(X(p), Y(p)) : ctx.moveTo(X(p), Y(p)));
    if (close) ctx.closePath();
    ctx.stroke();
    ctx.restore();
  }
  function poly(points, color, alpha) {
    if (points.length < 3) return;
    ctx.save();
    ctx.fillStyle = color;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    points.forEach((p, i) => i ? ctx.lineTo(X(p), Y(p)) : ctx.moveTo(X(p), Y(p)));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
    polyline(points, color, true, 2);
  }
  road.forEach(p => poly(p, '#4da3ff', 0.18));
  walkable.forEach(p => poly(p, '#39d98a', 0.15));
  if (calibration) {
    polyline(calibration.points, '#ffd166', true, 2.5);
    calibration.points.forEach(p => {
      ctx.fillStyle = '#ffd166'; ctx.beginPath();
      ctx.arc(X(p), Y(p), 4, 0, Math.PI * 2); ctx.fill();
    });
  }
  vehicles.forEach(v => {
    polyline(v.corners, '#ff9f43', true, 2.5);
    const c = v.corners.reduce((a, p) => [a[0] + p[0] / 4, a[1] + p[1] / 4], [0, 0]);
    ctx.fillStyle = '#ff9f43'; ctx.font = '13px system-ui';
    ctx.fillText('#' + v.track_id + ' ' + v.class, X(c) + 4, Y(c) - 4);
  });
  polyline(route, '#e879f9', false, 2.5, [6, 4]);
  polyline(current, '#ffffff', false, 2);
  current.forEach(p => {
    ctx.fillStyle = '#ffffff'; ctx.beginPath();
    ctx.arc(X(p), Y(p), 3.5, 0, Math.PI * 2); ctx.fill();
  });
  refresh();
}
function toImage(e) {
  const r = canvas.getBoundingClientRect();
  const x = (e.clientX - r.left) * (canvas.width / r.width);
  const y = (e.clientY - r.top) * (canvas.height / r.height);
  return [Math.round(x / scale), Math.round(y / scale)];
}
function setMode(next) {
  mode = next; current = [];
  document.querySelectorAll('#bar button[data-mode]').forEach(b => {
    b.classList.toggle('active', b.dataset.mode === next);
  });
  setStatus(next ? 'Mode: ' + next + ' — click points; Finish to close.' : 'Choose a mode.');
  draw();
}
document.querySelectorAll('#bar button[data-mode]').forEach(b => {
  b.addEventListener('click', () => setMode(b.dataset.mode));
});
canvas.addEventListener('click', e => {
  if (!mode) return;
  current.push(toImage(e));
  if (mode === 'calib' && current.length === 4) finishCalibration();
  if (mode === 'vehicle' && current.length === 4) finishVehicle();
  draw();
});
function finishCalibration() {
  const area = Math.abs(
    current.reduce((sum, p, i) => {
      const q = current[(i + 1) % current.length];
      return sum + p[0] * q[1] - q[0] * p[1];
    }, 0) / 2
  );
  if (area < 0.005 * IMG_W * IMG_H) {
    if (!confirm(
      'This calibration rectangle covers less than 0.5% of the image. ' +
      'A single vehicle is usually too small and makes the homography unstable. ' +
      'Use a large road segment instead. Continue anyway?'
    )) {
      current = []; draw(); return;
    }
  }
  const w = prompt('Calibration rectangle width (metres)', '10');
  const h = prompt('Calibration rectangle height (metres)', '40');
  if (!w || !h) { current = []; draw(); return; }
  calibration = { points: current.slice(), width_m: parseFloat(w), height_m: parseFloat(h) };
  current = []; setMode(null); setStatus('Calibration saved.');
}
function finishVehicle() {
  const id = prompt('Vehicle track id', '');
  const cls = prompt('Class name or id (mixer, PC-truck, 6, ...)', 'mixer');
  if (!id || !cls) { current = []; draw(); return; }
  vehicles.push({ track_id: parseInt(id, 10), class: cls, corners: current.slice() });
  current = []; setMode(null); setStatus('Vehicle quad saved: #' + id);
}
document.getElementById('finish').addEventListener('click', () => {
  if (!current.length) return;
  if (mode === 'road') { road.push(current); current = []; setMode('road'); }
  else if (mode === 'walkable') { walkable.push(current); current = []; setMode('walkable'); }
  else if (mode === 'route') { route = current; current = []; setMode(null); }
  else if (mode === 'calib') { finishCalibration(); }
  else if (mode === 'vehicle') { finishVehicle(); }
  draw();
});
document.getElementById('undo').addEventListener('click', () => {
  if (current.length) { current.pop(); }
  else if (mode === 'road') { current = road.pop() || []; }
  else if (mode === 'walkable') { current = walkable.pop() || []; }
  else if (mode === 'vehicle') { current = (vehicles.pop() || {corners: []}).corners; }
  draw();
});
document.getElementById('clear').addEventListener('click', () => { current = []; draw(); });
document.getElementById('download').addEventListener('click', () => {
  const data = {
    sequence: SEQ, frame_time_s: FRAME_TIME, image_size: [IMG_W, IMG_H],
    calibration, road_polygons: road, walkable_polygons: walkable,
    vehicles, route
  };
  const blob = new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = SEQ + '_annotations.json';
  a.click();
});
document.getElementById('load').addEventListener('change', event => {
  const file = event.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const data = JSON.parse(reader.result);
      road = data.road_polygons || [];
      walkable = data.walkable_polygons || [];
      vehicles = data.vehicles || [];
      route = data.route || [];
      calibration = data.calibration || null;
      current = [];
      draw();
      setStatus('Loaded ' + file.name + ' — replace the calibration/route as needed, then Download JSON.');
    } catch (err) {
      alert('Could not parse JSON: ' + err);
    }
  };
  reader.readAsText(file);
});
img.onload = () => { setStatus('Choose a mode.'); draw(); };
img.src = IMAGE_SRC;
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default="0001")
    parser.add_argument("--time", type=float, default=5.0)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/cmot")
    parser.add_argument("--out", type=Path, default=ROOT / "annotations")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required")

    video = args.data / "videos/test" / f"{args.sequence}.mp4"
    if not video.is_file():
        raise SystemExit(f"missing {video}")

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cmot_annotate_") as tmp:
        frame = Path(tmp) / "frame.png"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{args.time:g}", "-i", str(video),
                "-frames:v", "1", str(frame),
            ],
            check=True,
        )
        from PIL import Image

        image = Image.open(frame)
        width, height = image.size
        image_b64 = base64.b64encode(frame.read_bytes()).decode("ascii")

    html = (
        TEMPLATE.replace("__SEQ__", args.sequence)
        .replace("__TIME__", f"{args.time:g}")
        .replace("__W__", str(width))
        .replace("__H__", str(height))
        .replace("__IMAGE__", image_b64)
    )
    path = args.out / f"cmot_{args.sequence}_annotate.html"
    path.write_text(html, encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    print(
        "Open it in a browser, annotate, download the JSON, then place it at "
        f"configs/cmot/{args.sequence}_annotations.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

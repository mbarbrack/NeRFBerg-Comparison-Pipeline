#!/usr/bin/env python3
"""
00_estimate_scale.py

Estimates the scale factor (real-world units per COLMAP unit) using one of
three methods:

  1. interactive  — Opens a browser UI. Click two points on a known real-world
                    distance in the image. The script snaps to the nearest
                    reconstructed 3D point and computes the scale factor.

  2. manual       — Supply a known real-world distance and its corresponding
                    COLMAP distance (e.g. measured in MeshLab/CloudCompare).

  3. cameras      — Supply two image names whose real-world separation is known.
                    Reads their COLMAP camera positions and computes the baseline.

Outputs:  scale_factor.json   (consumed by 04_compare.py via --scale-factor)

Usage examples
--------------
# Interactive browser-based (most common)
python 00_estimate_scale.py --method interactive --sparse sparse/0 --images images/ --image-name frame_00064.JPG --real-distance 2.5 --unit m

# Manual
python 00_estimate_scale.py --method manual --real-distance 3.0 --colmap-distance 19.74 --unit m

# Camera baseline
python 00_estimate_scale.py --method cameras --sparse sparse/0 --image-name frame_00001.JPG --image-name-b frame_00120.JPG --real-distance 15.3 --unit m
"""

import argparse
import base64
import collections
import json
import os
import struct
import sys
import threading
import webbrowser
import numpy as np

# ── COLMAP binary readers ─────────────────────────────────────────────────────

Image   = collections.namedtuple("Image",   ["id","qvec","tvec","camera_id","name","xys","point3D_ids"])
Point3D = collections.namedtuple("Point3D", ["id","xyz","rgb","error","image_ids","point2D_idxs"])

def _read_bytes(fid, num_bytes, fmt):
    return struct.unpack("<" + fmt, fid.read(num_bytes))

def read_images_binary(path):
    images = {}
    with open(path, "rb") as fid:
        n = _read_bytes(fid, 8, "Q")[0]
        for _ in range(n):
            image_id  = _read_bytes(fid, 4,  "I")[0]
            qvec      = np.array(_read_bytes(fid, 32, "dddd"))
            tvec      = np.array(_read_bytes(fid, 24, "ddd"))
            camera_id = _read_bytes(fid, 4,  "I")[0]
            name = ""
            while True:
                c = fid.read(1).decode("utf-8")
                if c == "\x00":
                    break
                name += c
            num_pts = _read_bytes(fid, 8, "Q")[0]
            raw     = _read_bytes(fid, 24 * num_pts, "ddq" * num_pts) if num_pts else ()
            xys         = np.column_stack([raw[0::3], raw[1::3]]) if num_pts else np.zeros((0,2))
            point3D_ids = np.array(raw[2::3], dtype=np.int64) if num_pts else np.zeros(0, dtype=np.int64)
            images[image_id] = Image(image_id, qvec, tvec, camera_id, name, xys, point3D_ids)
    return images

def read_points3D_binary(path):
    points3D = {}
    with open(path, "rb") as fid:
        n = _read_bytes(fid, 8, "Q")[0]
        for _ in range(n):
            pid   = _read_bytes(fid, 8,  "Q")[0]
            xyz   = np.array(_read_bytes(fid, 24, "ddd"))
            rgb   = np.array(_read_bytes(fid, 3,  "BBB"))
            error = _read_bytes(fid, 8,  "d")[0]
            tlen  = _read_bytes(fid, 8,  "Q")[0]
            track = _read_bytes(fid, 8 * tlen, "ii" * tlen) if tlen else ()
            points3D[pid] = Point3D(pid, xyz, rgb, error,
                                    np.array(track[0::2]) if tlen else np.array([]),
                                    np.array(track[1::2]) if tlen else np.array([]))
    return points3D

def qvec2rotmat(qvec):
    w, x, y, z = qvec
    return np.array([
        [1-2*y*y-2*z*z, 2*x*y-2*w*z,   2*x*z+2*w*y],
        [2*x*y+2*w*z,   1-2*x*x-2*z*z, 2*y*z-2*w*x],
        [2*x*z-2*w*y,   2*y*z+2*w*x,   1-2*x*x-2*y*y],
    ])

def camera_center(image):
    R = qvec2rotmat(image.qvec)
    return -R.T @ image.tvec

# ── Browser UI ────────────────────────────────────────────────────────────────

HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Scale Estimator</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #1a1a2e; color: #eee; font-family: Arial, sans-serif; }
  h1 { padding: 16px 24px; background: #16213e; font-size: 1.1rem; color: #a8d8ea; }
  #info { padding: 10px 24px; background: #16213e; border-bottom: 1px solid #0f3460; font-size: 0.9rem; color: #ccc; }
  #status { padding: 10px 24px; font-size: 0.95rem; min-height: 36px; background: #0f3460; color: #a8d8ea; }
  #canvas-wrap { display: flex; justify-content: center; padding: 16px; overflow: auto; }
  canvas { cursor: crosshair; border: 2px solid #0f3460; max-width: 100%; }
  #controls { display: flex; gap: 12px; padding: 12px 24px; background: #16213e; }
  button { padding: 8px 20px; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem; }
  #btn-reset   { background: #e94560; color: #fff; }
  #btn-confirm { background: #0f9b58; color: #fff; }
  #btn-confirm:disabled { background: #555; cursor: not-allowed; }
  #result { padding: 16px 24px; font-size: 1rem; display: none; }
  #result.ok  { background: #0f9b58; color: #fff; }
  #result.err { background: #e94560; color: #fff; }
  #points-list { padding: 8px 24px; font-size: 0.82rem; color: #aaa; min-height: 40px; }
</style>
</head>
<body>
<h1>&#x1F4CF; COLMAP Scale Estimator &mdash; IMAGE_NAME_PLACEHOLDER</h1>
<div id="info">
  Real-world distance: <strong>REAL_DIST_PLACEHOLDER UNIT_PLACEHOLDER</strong> &nbsp;|&nbsp;
  Click two points whose real-world separation equals this distance.
  Yellow dots are COLMAP feature points &mdash; click near them for best accuracy.
</div>
<div id="status">Click point 1 of 2 &hellip;</div>
<div id="controls">
  <button id="btn-reset" onclick="reset()">&#x21BA; Reset</button>
  <button id="btn-confirm" onclick="confirm_pts()" disabled>&#x2714; Confirm &amp; Compute Scale</button>
</div>
<div id="points-list"></div>
<div id="canvas-wrap"><canvas id="c"></canvas></div>
<div id="result"></div>

<script>
const IMG_SRC   = "IMG_SRC_PLACEHOLDER";
const PTS_DATA  = PTS_JSON_PLACEHOLDER;
const REAL_DIST = REAL_DIST_JS_PLACEHOLDER;
const UNIT      = "UNIT_JS_PLACEHOLDER";

const canvas = document.getElementById("c");
const ctx    = canvas.getContext("2d");
const status = document.getElementById("status");
const plist  = document.getElementById("points-list");
const resultDiv = document.getElementById("result");

let clicks = [];
let img = new Image();

img.onload = () => {
  canvas.width  = img.naturalWidth;
  canvas.height = img.naturalHeight;
  draw();
};
img.src = IMG_SRC;

function nearest(x, y) {
  let best = null, bestD = Infinity;
  for (const p of PTS_DATA) {
    const d = Math.hypot(p.x - x, p.y - y);
    if (d < bestD) { bestD = d; best = p; }
  }
  return { pt: best, dist: bestD };
}

canvas.addEventListener("click", e => {
  if (clicks.length >= 2) return;
  const rect  = canvas.getBoundingClientRect();
  const scaleX = canvas.width  / rect.width;
  const scaleY = canvas.height / rect.height;
  const x = (e.clientX - rect.left) * scaleX;
  const y = (e.clientY - rect.top)  * scaleY;
  const { pt, dist } = nearest(x, y);
  if (!pt) { status.textContent = "No 3D point found near click - try elsewhere."; return; }
  clicks.push({ x, y, snapped: pt, snapDist: dist });
  draw();
  updateUI();
});

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0);
  ctx.fillStyle = "rgba(255,200,0,0.4)";
  for (const p of PTS_DATA) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 2.5, 0, Math.PI*2);
    ctx.fill();
  }
  const colors = ["#00e5ff","#ff4081"];
  for (let i = 0; i < clicks.length; i++) {
    const c = clicks[i];
    ctx.strokeStyle = "rgba(255,255,255,0.4)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(c.x, c.y);
    ctx.lineTo(c.snapped.x, c.snapped.y);
    ctx.stroke();
    ctx.fillStyle   = colors[i];
    ctx.strokeStyle = "#fff";
    ctx.lineWidth   = 2;
    ctx.beginPath();
    ctx.arc(c.snapped.x, c.snapped.y, 9, 0, Math.PI*2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#fff";
    ctx.font = "bold 14px Arial";
    ctx.fillText("P"+(i+1), c.snapped.x+12, c.snapped.y-8);
  }
  if (clicks.length === 2) {
    ctx.strokeStyle = "#ffeb3b";
    ctx.lineWidth   = 2;
    ctx.setLineDash([8,4]);
    ctx.beginPath();
    ctx.moveTo(clicks[0].snapped.x, clicks[0].snapped.y);
    ctx.lineTo(clicks[1].snapped.x, clicks[1].snapped.y);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function updateUI() {
  if (clicks.length === 1) {
    status.textContent = "Point 1 selected. Click point 2 ...";
    plist.innerHTML = formatPoint(0);
  } else if (clicks.length === 2) {
    status.textContent = "Both points selected. Press Confirm to compute scale.";
    plist.innerHTML = formatPoint(0) + " &nbsp;|&nbsp; " + formatPoint(1);
    document.getElementById("btn-confirm").disabled = false;
  }
}

function formatPoint(i) {
  const c = clicks[i];
  const xyz = c.snapped.xyz;
  return "P"+(i+1)+": pid="+c.snapped.pid+
         " xyz=["+xyz[0].toFixed(3)+", "+xyz[1].toFixed(3)+", "+xyz[2].toFixed(3)+"]"+
         " snap="+c.snapDist.toFixed(1)+"px";
}

function reset() {
  clicks = [];
  document.getElementById("btn-confirm").disabled = true;
  status.textContent = "Click point 1 of 2 ...";
  plist.innerHTML = "";
  resultDiv.style.display = "none";
  resultDiv.className = "";
  draw();
}

function confirm_pts() {
  const p1 = clicks[0].snapped.xyz;
  const p2 = clicks[1].snapped.xyz;
  const colmapDist = Math.sqrt(
    Math.pow(p1[0]-p2[0],2) + Math.pow(p1[1]-p2[1],2) + Math.pow(p1[2]-p2[2],2)
  );
  const factor = REAL_DIST / colmapDist;
  fetch("/save", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      point1_pid: clicks[0].snapped.pid, point1_xyz: p1,
      point2_pid: clicks[1].snapped.pid, point2_xyz: p2,
      colmap_dist: colmapDist, real_dist: REAL_DIST,
      unit: UNIT, scale_factor: factor
    })
  })
  .then(r => r.json())
  .then(data => {
    resultDiv.style.display = "block";
    resultDiv.className = "ok";
    resultDiv.innerHTML =
      "<strong>Scale factor: "+factor.toFixed(6)+" "+UNIT+"/unit</strong><br>"+
      "COLMAP distance: "+colmapDist.toFixed(4)+" units | Real distance: "+REAL_DIST+" "+UNIT+"<br>"+
      "Saved to: <code>"+data.output+"</code><br><br>"+
      "Pass to 04_compare.py: <code>--scale-factor "+factor.toFixed(6)+"</code>";
    status.textContent = "Done! You can close this window.";
  })
  .catch(err => {
    resultDiv.style.display = "block";
    resultDiv.className = "err";
    resultDiv.textContent = "Error saving: " + err;
  });
}
</script>
</body>
</html>
"""

def run_browser_ui(image_path, image_record, points3D, real_distance, unit, output_path):
    try:
        from flask import Flask, request, jsonify
    except ImportError:
        sys.exit("Flask is required for interactive mode.\nInstall with:  pip install flask")

    # Build projected 3D point list for this image
    valid_mask = image_record.point3D_ids > 0
    valid_xys  = image_record.xys[valid_mask]
    valid_pids = image_record.point3D_ids[valid_mask]
    pts_list = []
    for i, pid in enumerate(valid_pids):
        p3d = points3D.get(int(pid))
        if p3d is not None:
            pts_list.append({
                "x": float(valid_xys[i][0]),
                "y": float(valid_xys[i][1]),
                "pid": int(pid),
                "xyz": [float(v) for v in p3d.xyz]
            })

    # Encode image as base64
    ext  = os.path.splitext(image_path)[1].lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg","jpeg") else "image/png"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    img_src = f"data:{mime};base64,{b64}"

    html = (HTML_TEMPLATE
        .replace("IMAGE_NAME_PLACEHOLDER", os.path.basename(image_path))
        .replace("REAL_DIST_PLACEHOLDER",  str(real_distance))
        .replace("UNIT_PLACEHOLDER",       unit)
        .replace('"IMG_SRC_PLACEHOLDER"',  json.dumps(img_src))
        .replace("PTS_JSON_PLACEHOLDER",   json.dumps(pts_list))
        .replace("REAL_DIST_JS_PLACEHOLDER", str(real_distance))
        .replace("UNIT_JS_PLACEHOLDER",    unit)
    )

    app = Flask(__name__)

    @app.route("/")
    def index():
        return html

    @app.route("/save", methods=["POST"])
    def save():
        data = request.get_json()
        factor = data["scale_factor"]
        out = {
            "scale_factor":    factor,
            "unit":            unit,
            "method":          "interactive",
            "real_distance":   real_distance,
            "colmap_distance": data["colmap_dist"],
            "point1_pid":      data["point1_pid"],
            "point1_xyz":      data["point1_xyz"],
            "point2_pid":      data["point2_pid"],
            "point2_xyz":      data["point2_xyz"],
            "notes": f"1 COLMAP unit = {factor:.6f} {unit}. Multiply all COLMAP distances by this value."
        }
        with open(output_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n  Scale factor : {factor:.6f} {unit}/unit")
        print(f"  Saved to     : {output_path}")
        print(f"  Pass to 04_compare.py:  --scale-factor {factor:.6f}\n")
        def shutdown():
            import time; time.sleep(1); os._exit(0)
        threading.Thread(target=shutdown, daemon=True).start()
        return jsonify({"output": output_path, "scale_factor": factor})

    port = 5050
    print(f"\n  Opening browser at http://localhost:{port}")
    print(f"  Image : {os.path.basename(image_path)}")
    print(f"  {len(pts_list)} 3D feature points loaded")
    print(f"  Yellow dots = COLMAP feature points")
    print(f"  Click two points {real_distance} {unit} apart, then Confirm.\n")
    threading.Timer(1.2, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)

# ── Scale computation ─────────────────────────────────────────────────────────

def compute_scale(colmap_dist, real_dist, unit):
    if colmap_dist <= 0:
        sys.exit("COLMAP distance is zero — the two points may be identical.")
    factor = real_dist / colmap_dist
    print(f"\n  COLMAP distance : {colmap_dist:.6f} units")
    print(f"  Real distance   : {real_dist} {unit}")
    print(f"  Scale factor    : {factor:.6f} {unit}/unit")
    return factor

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Estimate COLMAP scale factor from a known real-world reference.")
    parser.add_argument("--method", required=True, choices=["interactive","manual","cameras"])
    parser.add_argument("--sparse",          default=None)
    parser.add_argument("--images",          default=None)
    parser.add_argument("--image-name",      default=None)
    parser.add_argument("--image-name-b",    default=None)
    parser.add_argument("--real-distance",   type=float, required=True)
    parser.add_argument("--colmap-distance", type=float, default=None)
    parser.add_argument("--unit",   default="m")
    parser.add_argument("--output", default="scale_factor.json")
    args = parser.parse_args()

    if args.method == "manual":
        if args.colmap_distance is None:
            sys.exit("--colmap-distance is required for --method manual.")
        factor = compute_scale(args.colmap_distance, args.real_distance, args.unit)
        out = {"scale_factor": factor, "unit": args.unit, "method": "manual",
               "real_distance": args.real_distance, "colmap_distance": args.colmap_distance,
               "notes": f"1 COLMAP unit = {factor:.6f} {args.unit}."}
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        print(f"  Saved to: {args.output}\n")

    elif args.method == "cameras":
        if not args.sparse:
            sys.exit("--sparse is required for --method cameras.")
        if not args.image_name or not args.image_name_b:
            sys.exit("--image-name and --image-name-b required for --method cameras.")
        images  = read_images_binary(os.path.join(args.sparse, "images.bin"))
        by_name = {img.name: img for img in images.values()}
        for name in (args.image_name, args.image_name_b):
            if name not in by_name:
                sys.exit(f"Image '{name}' not found in sparse reconstruction.")
        c1 = camera_center(by_name[args.image_name])
        c2 = camera_center(by_name[args.image_name_b])
        colmap_dist = float(np.linalg.norm(c1 - c2))
        factor = compute_scale(colmap_dist, args.real_distance, args.unit)
        out = {"scale_factor": factor, "unit": args.unit, "method": "cameras",
               "real_distance": args.real_distance,
               "image_a": args.image_name, "image_b": args.image_name_b,
               "notes": f"1 COLMAP unit = {factor:.6f} {args.unit}."}
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        print(f"  Saved to: {args.output}\n")

    elif args.method == "interactive":
        if not args.sparse:
            sys.exit("--sparse is required for --method interactive.")
        if not args.images:
            sys.exit("--images is required for --method interactive.")
        if not args.image_name:
            sys.exit("--image-name is required for --method interactive.")
        print("\nLoading COLMAP reconstruction...")
        images   = read_images_binary(os.path.join(args.sparse, "images.bin"))
        points3D = read_points3D_binary(os.path.join(args.sparse, "points3D.bin"))
        print(f"  Loaded {len(images)} images, {len(points3D)} 3D points.")
        by_name = {img.name: img for img in images.values()}
        if args.image_name not in by_name:
            sys.exit(f"Image '{args.image_name}' not found in reconstruction.")
        image_record = by_name[args.image_name]
        image_path   = os.path.join(args.images, args.image_name)
        if not os.path.exists(image_path):
            sys.exit(f"Image file not found: {image_path}")
        run_browser_ui(image_path, image_record, points3D,
                       args.real_distance, args.unit, args.output)

if __name__ == "__main__":
    main()
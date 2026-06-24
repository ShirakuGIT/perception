"""Software vertex-color splat of the posed meshes from the CAPTURE camera viewpoint, over the RGB.
Shows SAM3D's true per-vertex colors (PyBullet can't). Aligned meshes are camera-frame, so projecting
with cam_K places them on their real objects in the photo. z-buffered across all meshes.
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import trimesh

ap = argparse.ArgumentParser()
ap.add_argument("--cap", required=True)
ap.add_argument("--mesh-dir", default="perception/aligned_meshes")
ap.add_argument("--bg", choices=["rgb", "gray"], default="rgb")
ap.add_argument("--splat", type=int, default=2, help="splat half-size px")
args = ap.parse_args()
cap = Path(args.cap)
ck = json.loads((cap/"cam_K.json").read_text())
fx, fy, cx, cy = ck["fx"], ck["fy"], ck["cx"], ck["cy"]
rgb = iio.imread(cap/"rgb.png")[:, :, :3]
H, W = rgb.shape[:2]
img = rgb.copy() if args.bg == "rgb" else np.full((H, W, 3), 235, np.uint8)
zbuf = np.full((H, W), 1e9, np.float32)

U, V, Z, C = [], [], [], []
for gp in sorted((cap/args.mesh_dir).glob("*_aligned.glb")):
    m = trimesh.load(gp, force="mesh")
    if not isinstance(m, trimesh.Trimesh):
        continue
    vts = np.asarray(m.vertices); col = np.asarray(m.visual.vertex_colors)[:, :3]
    z = vts[:, 2]; ok = z > 1e-3
    u = (fx*vts[:, 0]/z + cx); v = (fy*vts[:, 1]/z + cy)
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    U.append(u[ok]); V.append(v[ok]); Z.append(z[ok]); C.append(col[ok])
U = np.concatenate(U); V = np.concatenate(V); Z = np.concatenate(Z); C = np.concatenate(C)
order = np.argsort(-Z)                       # far first; near overwrites
U, V, Z, C = U[order].astype(int), V[order].astype(int), Z[order], C[order]
s = args.splat
for du in range(-s, s+1):
    for dv in range(-s, s+1):
        uu = np.clip(U+du, 0, W-1); vv = np.clip(V+dv, 0, H-1)
        win = Z < zbuf[vv, uu]
        img[vv[win], uu[win]] = C[win]
        zbuf[vv[win], uu[win]] = Z[win]
out = cap/"perception"/"camview_splat.png"
out.parent.mkdir(exist_ok=True)
iio.imwrite(out, img)
print(f"wrote {out}")

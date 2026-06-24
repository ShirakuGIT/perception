"""Draw FoundationPose 3D bounding boxes on the RGB (the 'track_vis' the FP wrapper doesn't emit).
Each posed mesh (aligned_*.glb, camera frame) → oriented bbox → project 8 corners via cam_K → draw.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import trimesh

matplotlib.use("Agg")
import imageio.v2 as iio
import matplotlib.pyplot as plt

EDGES = [(0,1),(1,3),(3,2),(2,0),(4,5),(5,7),(7,6),(6,4),(0,4),(1,5),(2,6),(3,7)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", required=True)
    ap.add_argument("--mesh-dir", default="perception/aligned_meshes")
    args = ap.parse_args()
    cap = Path(args.cap)
    ck = json.loads((cap/"cam_K.json").read_text())
    fx, fy, cx, cy = ck["fx"], ck["fy"], ck["cx"], ck["cy"]
    rgb = iio.imread(cap/"rgb.png")[:, :, :3]

    fig, ax = plt.subplots(figsize=(16, 9), dpi=110)
    ax.imshow(rgb)
    cmap = plt.get_cmap("tab10")
    mdir = cap/args.mesh_dir
    for i, gp in enumerate(sorted(mdir.glob("*_aligned.glb"))):
        slug = gp.stem.replace("_aligned", "")
        m = trimesh.load(gp, force="mesh")
        if not isinstance(m, trimesh.Trimesh):
            continue
        corners = np.asarray(m.bounding_box_oriented.vertices)   # (8,3) camera frame
        z = np.clip(corners[:, 2], 1e-6, None)
        u = fx*corners[:, 0]/z + cx; v = fy*corners[:, 1]/z + cy
        col = cmap(i % 10)
        for a, b in EDGES:
            ax.plot([u[a], u[b]], [v[a], v[b]], color=col, lw=1.8, alpha=0.9)
        ax.text(u.mean(), v.min()-6, slug, color="white", fontsize=8, weight="bold",
                ha="center", bbox=dict(boxstyle="round", fc=col, ec="k", alpha=0.85))
    ax.axis("off")
    ax.set_title("FoundationPose 3D pose boxes on RGB")
    out = cap/"perception"/"pose_boxes.png"
    fig.savefig(out, bbox_inches="tight"); print(f"wrote {out}")


if __name__ == "__main__":
    main()

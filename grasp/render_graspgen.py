"""Stage 3: render per-instance GraspGen grasps. Static PNGs (top-down + side) for remote
viewing, plus optional viser. Each instance's grasps are colored distinctly — visual proof
that grasps are bound to the correct object with NO centroid association.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from capture_io import depth_to_scene_pc, load_capture

from perception.config import load_config

# GraspGen franka_panda gripper control points (grasp frame): origin=wrist, approach=+Z,
# fingertips at z=0.105, finger spread ±0.053 along X. (from load_control_points_for_visualization)
GRIPPER_CP = np.array([
    [0.053, 0.0, 0.105], [0.053, 0.0, 0.053], [0.0, 0.0, 0.053], [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.053], [-0.053, 0.0, 0.053], [-0.053, 0.0, 0.105],
], dtype=np.float32)

def gripper_polyline(T):
    """7x3 control points transformed into world by grasp pose T (4x4)."""
    return GRIPPER_CP @ T[:3, :3].T + T[:3, 3]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", required=True)
    ap.add_argument("--per-inst", type=int, default=12, help="grasps drawn per instance")
    ap.add_argument("--grasps", default="grasps_out.npz", help="grasp npz in cap dir")
    ap.add_argument("--tag", default="graspgen", help="output filename tag")
    ap.add_argument("--viser", action="store_true")
    args = ap.parse_args()
    cap = Path(args.cap)

    cfg = load_config()
    scene_bounds = (-0.6, -0.6, -0.05, 0.7, 0.6, 0.5)
    depth, rgb, K, T = load_capture(cap, cfg.paths.handeye, prefer_fs=True)
    scene, scene_col = depth_to_scene_pc(depth, K, T, scene_bounds, rgb=rgb)
    gd = np.load(cap / args.grasps, allow_pickle=True)
    cd = np.load(cap / "instance_clouds.npz", allow_pickle=True)
    n = int(gd["n_inst"][0])
    cmap = plt.get_cmap("tab10")

    def subsample(g):
        if len(g) <= args.per_inst:
            return g
        idx = np.linspace(0, len(g) - 1, args.per_inst).astype(int)
        return g[idx]

    # ---- static: top-down (x-y) + side (x-z) ----
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(20, 9), dpi=110)
    ax.scatter(scene[:, 0], scene[:, 1], s=1, c=scene_col / 255.0, alpha=0.25, linewidths=0)
    ax2.scatter(scene[:, 0], scene[:, 2], s=1, c=scene_col / 255.0, alpha=0.25, linewidths=0)
    for i in range(n):
        k = f"inst{i}_grasps"
        if k not in gd:
            continue
        g = subsample(gd[k]); col = cmap(i % 10)
        # fingertip-midpoint = the actual contact point (should land ON the object)
        tips = []
        for j in range(len(g)):
            pl = gripper_polyline(g[j])         # 7x3 gripper in world
            ax.plot(pl[:, 0], pl[:, 1], color=col, lw=1.1, alpha=0.85)
            ax2.plot(pl[:, 0], pl[:, 2], color=col, lw=1.1, alpha=0.85)
            tips.append(0.5 * (pl[0] + pl[6]))  # midpoint between the two fingertips
        tips = np.array(tips)
        ax.scatter(tips[:, 0], tips[:, 1], s=10, color=col, edgecolors="k", linewidths=0.3, zorder=3)
        ax2.scatter(tips[:, 0], tips[:, 2], s=10, color=col, edgecolors="k", linewidths=0.3, zorder=3)
        cen = gd[k][:, :3, 3].mean(0)
        ax.text(cen[0], cen[1], str(i), color="white", fontsize=13, weight="bold",
                ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="circle", fc=col, ec="black"))
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal"); ax.invert_yaxis()
    ax.grid(alpha=0.3); ax.set_title("GraspGen per-instance grasps — TOP-DOWN (x-y)")
    ax2.set_xlabel("x (m)"); ax2.set_ylabel("z (m)"); ax2.set_aspect("equal")
    ax2.grid(alpha=0.3); ax2.set_title("SIDE (x-z)")
    out = cap / f"{args.tag}_grasps.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print(f"[render] wrote {out}")

    if args.viser:
        import os
        import time

        import viser
        srv = viser.ViserServer(port=int(os.environ.get("VISER_PORT", "8080")))
        # faint full scene for context
        srv.scene.add_point_cloud("scene", points=scene.astype(np.float32),
                                  colors=(scene_col * 0 + 200).astype(np.uint8), point_size=0.0018)
        # per-instance INPUT clouds fed to GraspGen, colored by instance id (the SAM crops)
        for i in range(n):
            kc = f"inst{i}_pc"
            if kc not in cd:
                continue
            pcc = cd[kc].astype(np.float32)
            icol = (np.array(cmap(i % 10)[:3]) * 255).astype(np.uint8)
            srv.scene.add_point_cloud(f"input_inst/{i}", points=pcc,
                                      colors=np.tile(icol, (len(pcc), 1)), point_size=0.004)
        for i in range(n):
            k = f"inst{i}_grasps"
            if k not in gd:
                continue
            g = subsample(gd[k]); col = (np.array(cmap(i % 10)[:3]) * 255).astype(np.uint8)
            segs = []
            for j in range(len(g)):
                pl = gripper_polyline(g[j])     # 7x3
                for s in range(len(pl) - 1):
                    segs.append([pl[s], pl[s + 1]])
            segs = np.array(segs, dtype=np.float32)
            srv.scene.add_line_segments(f"gripper/{i}", points=segs,
                                        colors=np.tile(col, (len(segs), 2, 1)).astype(np.uint8),
                                        line_width=2.0)
        print(f"[render] viser on http://localhost:{os.environ.get('VISER_PORT','8080')} (Ctrl-C to stop)")
        while True:
            time.sleep(1)

if __name__ == "__main__":
    main()

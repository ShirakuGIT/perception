#!/usr/bin/env python3
"""ab_build_clouds.py — Build per-instance point clouds from masks + depth (for A/B grasp testing).

Self-contained: no robot_state/handeye needed. Produces instance_clouds.npz in the format
ws_capgrasp_refine.py / ws_graspgen_infer.py expect. Clouds are in CAMERA frame (not robot-local),
which is fine for grasp generation — both backends center the cloud internally.

Usage (run on workstation, in any env with numpy + PIL):
    python ab_build_clouds.py --run-dir ~/perception_ws/unified_runs/<run> --out instance_clouds.npz
"""
import argparse
import glob
from pathlib import Path

import numpy as np
from PIL import Image


def depth_to_pointmap(depth_m, K):
    H, W = depth_m.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - cx) * depth_m / fx
    y = (v - cy) * depth_m / fy
    return np.stack([x, y, depth_m], axis=-1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="unified_run dir with inputs/ + segmentation/")
    ap.add_argument("--out", default="instance_clouds.npz")
    ap.add_argument("--min-pts", type=int, default=100, help="min points per instance")
    args = ap.parse_args()

    rd = Path(args.run_dir)
    depth = np.array(Image.open(rd / "inputs" / "depth_fs.png"), dtype=np.float32) / 1000.0
    K = np.loadtxt(rd / "inputs" / "cam_K.txt").reshape(3, 3)
    rgb = np.array(Image.open(rd / "inputs" / "rgb.png").convert("RGB"))
    pointmap = depth_to_pointmap(depth, K)

    mask_files = sorted(glob.glob(str(rd / "segmentation" / "mask_*.png")))
    print(f"[ab-build] {len(mask_files)} masks, depth {depth.shape}, zeros={np.sum(depth==0)}")

    out = {}
    idx = 0
    names = []
    for mf in mask_files:
        slug = Path(mf).stem.replace("mask_", "")
        mask = np.array(Image.open(mf).convert("L")) > 128
        pts = pointmap[mask]
        valid = pts[:, 2] > 0.01
        pts = pts[valid]
        if len(pts) < args.min_pts:
            print(f"  {slug}: {len(pts)} pts — SKIP (min {args.min_pts})")
            continue
        col = rgb[mask][valid].astype(np.uint8)
        out[f"inst{idx}_pc"] = pts.astype(np.float32)
        out[f"inst{idx}_col"] = col
        names.append(slug)
        print(f"  inst{idx}: {slug} — {len(pts)} pts, Z=[{pts[:,2].min():.2f},{pts[:,2].max():.2f}]m")
        idx += 1

    out["n_inst"] = np.array([idx])
    np.savez_compressed(args.out, **out)
    print(f"[ab-build] {idx} instances -> {args.out}")
    print(json.dumps(names) if (json := __import__('json')) else "")


if __name__ == "__main__":
    main()

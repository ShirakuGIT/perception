"""capture_io.py — shared capture-loading + scene-cloud helpers for the grasp pipeline.

Pure functions only; deployment-specific values (handeye path, workspace bbox) are passed in
by the caller from `perception.config`. Used by `build_instance_clouds_sam.py`,
`render_graspgen.py`, and any viz that needs the robot-local scene point cloud.
"""
import json
from pathlib import Path

import numpy as np


def load_capture(cap_dir, handeye_json, prefer_fs=True):
    """Load a capture dir -> (depth_m, rgb, K(3,3), T_base_cam(4,4)).

    T_base_cam = O_T_EE @ T_cam_flange (robot-base-local = downstream world frame).
    prefer_fs: use FoundationStereo depth_fs.png (16-bit mm) when present -- denser/cleaner
    than raw depth_m.npy.
    """
    import imageio.v2 as iio
    cap_dir = Path(cap_dir)
    fs = cap_dir / "depth_fs.png"
    if prefer_fs and fs.exists():
        depth = iio.imread(fs).astype(np.float32) / 1000.0
    else:
        depth = np.load(cap_dir / "depth_m.npy").astype(np.float32)
    rgb = iio.imread(cap_dir / "rgb.png")[:, :, :3].astype(np.uint8)
    ck = json.load(open(cap_dir / "cam_K.json"))
    K = np.array([[ck["fx"], 0, ck["cx"]], [0, ck["fy"], ck["cy"]], [0, 0, 1]], float)
    rs = json.load(open(cap_dir / "robot_state.json"))
    O_T_EE = np.array(rs["O_T_EE"], float).reshape(4, 4)
    T_cam_flange = np.array(json.load(open(handeye_json))["T_cam_flange"], float)
    T_base_cam = O_T_EE @ T_cam_flange
    return depth, rgb, K, T_base_cam


def depth_to_scene_pc(depth, K, T_base_cam, bounds, rgb=None, max_pts=120000):
    """Backproject depth -> robot-local scene point cloud, cropped to `bounds` (xmin,ymin,zmin,xmax,ymax,zmax).

    Returns (points (N,3), colors (N,3) uint8 or None).
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    pts_cam = np.stack([x, y, z], -1).reshape(-1, 3)
    valid = depth.reshape(-1) > 0
    pts_cam = pts_cam[valid]
    cols = rgb.reshape(-1, 3)[valid] if rgb is not None else None
    R, t = T_base_cam[:3, :3], T_base_cam[:3, 3]
    pts = pts_cam @ R.T + t
    b = np.asarray(bounds)
    m = np.all(pts > b[:3], 1) & np.all(pts < b[3:], 1)
    pts = pts[m]
    if cols is not None:
        cols = cols[m]
    if len(pts) > max_pts:
        idx = np.random.choice(len(pts), max_pts, replace=False)
        pts = pts[idx]
        cols = cols[idx] if cols is not None else None
    return pts, cols


def backproject_mask(mask, depth, K, T):
    """Backproject masked depth pixels to the frame of T (4,4). Returns (pts (N,3), (xs, ys))."""
    ys, xs = np.where(mask > 0)
    z = depth[ys, xs]
    ok = z > 0
    xs, ys, z = xs[ok], ys[ok], z[ok]
    X = (xs - K[0, 2]) * z / K[0, 0]
    Y = (ys - K[1, 2]) * z / K[1, 1]
    cam = np.stack([X, Y, z], 1)
    return cam @ T[:3, :3].T + T[:3, 3], (xs, ys)

"""stereo_depth.py — FoundationStereo depth refinement step.
Run inside 'foundation_stereo' conda env (cwd = FoundationStereo repo root).

Takes D415 IR stereo pair → FoundationStereo disparity → metric depth
aligned to the RGB/color camera frame (same size and intrinsics as rgb.png).

Usage:
    conda run -n foundation_stereo python stereo_depth.py \
        --ir-left  /path/to/ir_left.png \
        --ir-right /path/to/ir_right.png \
        --ir-K     /path/to/ir_K.txt \
        --cam-K    /path/to/cam_K.json \
        --out      /path/to/depth_fs.png  (16-bit uint16 mm)

K.txt format (FoundationStereo standard):
    Line 1: fx 0 cx 0 fy cy 0 0 1   (flattened 3×3 IR left intrinsics)
    Line 2: baseline_metres

cam_K.json must contain:
    fx, fy, cx, cy, width, height       ← color camera intrinsics
    ir1_to_color.rotation, ir1_to_color.translation  ← IR→color extrinsics
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# FS root computation — kept at module level so align_depth_ir_to_color is importable
# without the GPU deps below.
_FS_ROOT = Path(os.environ.get(
    "FS_ROOT",
    str(Path(__file__).resolve().parent.parent.parent / "FoundationStereo")
))

logging.basicConfig(level=logging.INFO, format="[FS] %(message)s")

def align_depth_ir_to_color(
    depth_ir: np.ndarray,     # H×W float32, metres, in IR left frame
    ir_fx: float, ir_fy: float, ir_cx: float, ir_cy: float,
    R_ir_to_color: np.ndarray,   # 3×3
    t_ir_to_color: np.ndarray,   # 3,
    col_fx: float, col_fy: float, col_cx: float, col_cy: float,
    col_h: int, col_w: int,
) -> np.ndarray:
    """Reproject IR-frame depth into color camera frame.

    Scatter-writes each valid IR pixel to its colour-frame location.
    Where multiple IR pixels land in the same color pixel, the closest
    (smallest Z) is kept. Remaining holes are filled with a small
    morphological close to remove salt-and-pepper gaps.
    """
    rows, cols_idx = np.mgrid[0:depth_ir.shape[0], 0:depth_ir.shape[1]]
    valid = depth_ir > 0.01   # exclude invalid zeros

    Z = depth_ir[valid].astype(np.float64)
    X = (cols_idx[valid] - ir_cx) * Z / ir_fx
    Y = (rows[valid]     - ir_cy) * Z / ir_fy
    pts = np.stack([X, Y, Z], axis=1)  # N×3

    # Transform to color frame
    pts_col = (R_ir_to_color @ pts.T).T + t_ir_to_color   # N×3

    # Project to color image plane
    u = pts_col[:, 0] / pts_col[:, 2] * col_fx + col_cx
    v = pts_col[:, 1] / pts_col[:, 2] * col_fy + col_cy
    z = pts_col[:, 2]

    u_i = np.round(u).astype(np.int32)
    v_i = np.round(v).astype(np.int32)

    # Keep only pixels inside color image
    in_bounds = (u_i >= 0) & (u_i < col_w) & (v_i >= 0) & (v_i < col_h) & (z > 0)
    u_i, v_i, z = u_i[in_bounds], v_i[in_bounds], z[in_bounds]

    # For overlapping pixels keep closest (sort far→near, last write wins)
    order = np.argsort(z)[::-1]
    u_i, v_i, z = u_i[order], v_i[order], z[order]

    depth_out = np.zeros((col_h, col_w), dtype=np.float32)
    depth_out[v_i, u_i] = z.astype(np.float32)

    # Fill small holes with morphological close (3×3 kernel)
    kernel = np.ones((3, 3), np.uint8)
    mask   = (depth_out > 0).astype(np.uint8)
    mask_c = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # For newly covered pixels, use nearest-neighbor from valid neighbours
    # erode (min-filter) fills holes with nearest foreground depth.
    # dilate (max-filter) would propagate far/background depth into holes.
    depth_dil = cv2.erode(depth_out, kernel)
    fill_mask = (mask == 0) & (mask_c == 1)
    depth_out[fill_mask] = depth_dil[fill_mask]

    return depth_out   # metres, float32

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ir-left",  required=True)
    ap.add_argument("--ir-right", required=True)
    ap.add_argument("--ir-K",     required=True, help="FoundationStereo K.txt")
    ap.add_argument("--cam-K",    required=True, help="cam_K.json with ir1_to_color")
    ap.add_argument("--out",      required=True, help="Output depth PNG (16-bit mm)")
    ap.add_argument("--ckpt-dir", default="pretrained_models/23-51-11/model_best_bp2.pth")
    ap.add_argument("--valid-iters", type=int, default=32)
    ap.add_argument("--scale",    type=float, default=1.0)
    args = ap.parse_args()

    # GPU deps imported here (not at module level) so align_depth_ir_to_color is testable
    # without torch/imageio/omegaconf/FoundationStereo installed.
    import imageio
    import torch
    from omegaconf import OmegaConf
    if str(_FS_ROOT) not in sys.path:
        sys.path.insert(0, str(_FS_ROOT))
    sys.path.insert(0, str(Path(__file__).parent))
    from core.foundation_stereo import FoundationStereo as _FS
    from core.utils.utils import InputPadder
    from Utils import set_logging_format, set_seed

    set_logging_format()
    set_seed(0)
    torch.autograd.set_grad_enabled(False)

    ckpt_dir = args.ckpt_dir
    cfg = OmegaConf.load(f"{os.path.dirname(ckpt_dir)}/cfg.yaml")
    if "vit_size" not in cfg:
        cfg["vit_size"] = "vitl"
    cfg["valid_iters"] = args.valid_iters
    cfg["scale"]       = args.scale

    model = _FS(cfg)
    ckpt  = torch.load(ckpt_dir, weights_only=False)
    logging.info(f"ckpt step={ckpt['global_step']} epoch={ckpt['epoch']}")
    model.load_state_dict(ckpt["model"])
    model.cuda()
    model.eval()

    # D415 IR images are grayscale → expand to 3-ch so FS model gets expected shape
    ir_l = imageio.imread(args.ir_left)
    ir_r = imageio.imread(args.ir_right)
    if ir_l.ndim == 2:
        ir_l = np.stack([ir_l, ir_l, ir_l], axis=2)
        ir_r = np.stack([ir_r, ir_r, ir_r], axis=2)
    logging.info(f"IR pair: {ir_l.shape}")

    scale = args.scale
    if scale != 1.0:
        ir_l = cv2.resize(ir_l, None, fx=scale, fy=scale)
        ir_r = cv2.resize(ir_r, None, fx=scale, fy=scale)

    t_l = torch.as_tensor(ir_l).cuda().float()[None].permute(0, 3, 1, 2)
    t_r = torch.as_tensor(ir_r).cuda().float()[None].permute(0, 3, 1, 2)
    padder = InputPadder(t_l.shape, divis_by=32)
    t_l, t_r = padder.pad(t_l, t_r)

    with torch.no_grad():
        disp = model(t_l, t_r, iters=args.valid_iters, test_mode=True)
    disp = padder.unpad(disp)
    disp_np = disp[0, 0].cpu().numpy()   # H×W, pixels

    lines = Path(args.ir_K).read_text().strip().split("\n")
    ir_K_flat  = np.array([float(x) for x in lines[0].split()])
    ir_baseline = float(lines[1])
    ir_fx = ir_K_flat[0] * scale   # scale intrinsics if image was resized
    ir_fy = ir_K_flat[4] * scale
    ir_cx = ir_K_flat[2] * scale
    ir_cy = ir_K_flat[5] * scale

    # depth = baseline * focal_length / disparity
    # disparity is already in pixels at the (possibly scaled) IR resolution
    disp_safe = np.maximum(disp_np, 0.01)
    depth_ir  = (ir_baseline * ir_fx / disp_safe).astype(np.float32)  # metres
    depth_ir[disp_np < 0.1] = 0   # mark near-zero disparity as invalid

    with open(args.cam_K) as f:
        cam_k = json.load(f)

    col_fx = cam_k["fx"];  col_fy = cam_k["fy"]
    col_cx = cam_k["cx"];  col_cy = cam_k["cy"]
    col_h  = cam_k["height"]; col_w = cam_k["width"]

    ir1_to_color = cam_k.get("ir1_to_color", {})
    if ir1_to_color:
        R = np.array(ir1_to_color["rotation"]).reshape(3, 3)
        t = np.array(ir1_to_color["translation"])
    else:
        # Fallback: identity (IR and color camera nearly co-located on D415)
        logging.warning("ir1_to_color not in cam_K.json — using identity transform")
        R = np.eye(3)
        t = np.zeros(3)

    logging.info(f"Aligning {depth_ir.shape} IR depth → {col_w}×{col_h} color frame ...")
    depth_color = align_depth_ir_to_color(
        depth_ir,
        ir_fx, ir_fy, ir_cx, ir_cy,
        R, t,
        col_fx, col_fy, col_cx, col_cy,
        col_h, col_w,
    )

    depth_mm = (depth_color * 1000.0).clip(0, 65535).astype(np.uint16)
    cv2.imwrite(args.out, depth_mm)

    valid = depth_mm > 0
    logging.info(f"Saved FoundationStereo depth → {args.out}")
    logging.info(f"  valid pixels: {valid.sum()} / {depth_mm.size} "
                 f"({100*valid.mean():.1f}%)")
    if valid.any():
        logging.info(f"  depth range: [{depth_mm[valid].min()/1000:.3f}, "
                     f"{depth_mm[valid].max()/1000:.3f}] m")

if __name__ == "__main__":
    main()

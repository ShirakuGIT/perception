"""run_sam3d_recon.py — per-object SAM3D reconstruction using FoundationStereo depth.

Usage (run from the sam-3d-objects checkout so the relative config path resolves):
    CONDA_PREFIX=/path/to/envs/sam3d-objects \
      python run_sam3d_recon.py \
      --exp-dir /path/to/experiment/ \
      --seg-dir  /path/to/segmentation/ \
      --out-dir  /path/to/output_recon/

Reads:
  {exp_dir}/inputs/depth_fs.png  (FoundationStereo depth, 16-bit mm)
  {exp_dir}/inputs/rgb.png
  {exp_dir}/inputs/cam_K.txt
  {seg_dir}/mask_*.png

Writes:
  {out_dir}/{slug}_raw.ply           (Gaussian splat in model canonical space)
  {out_dir}/{slug}_metric.ply        (Gaussian splat in metric camera frame)
  {out_dir}/{slug}_scale.txt         (scale, rotation, translation tensors)
  {out_dir}/{slug}_metric_fp.glb     (canonical metric mesh, centered — for FoundationPose)
"""
from __future__ import annotations

import argparse
import os
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Must run from the sam-3d-objects checkout (config: checkpoints/hf/pipeline.yaml is a relative path)
sys.path.insert(0, str(Path(__file__).parent / "notebook"))
from inference import Inference, make_scene

def depth_to_pointmap(depth_m: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Convert metric depth map to XYZ pointmap [OpenCV conv: +X right, +Y down, +Z fwd]."""
    H, W = depth_m.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - cx) * depth_m / fx
    y = (v - cy) * depth_m / fy
    return np.stack([x, y, depth_m], axis=-1).astype(np.float32)

def _make_safe_normalize(original_normalize):
    import torch
    def safe_normalize(pointmap, mask, scale=None, shift=None):
        # Survive empty mask without crashing pointmap normaliser
        if mask.sum() == 0:
            return pointmap, 1.0, torch.zeros(pointmap.shape[-1], device=pointmap.device)
        try:
            return original_normalize(pointmap, mask, scale, shift)
        except RuntimeError:
            finite_mask = torch.isfinite(pointmap).all(dim=-1)
            if finite_mask.sum() == 0:
                return pointmap, 1.0, torch.zeros(pointmap.shape[-1], device=pointmap.device)
            return original_normalize(pointmap, finite_mask, scale, shift)
    return safe_normalize

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir",  required=True, help="Experiment dir with inputs/")
    ap.add_argument("--seg-dir",  required=True, help="Dir with mask_*.png")
    ap.add_argument("--out-dir",  required=True, help="Output reconstruction dir")
    ap.add_argument("--depth-file", default="depth_fs.png",
                    help="Which depth file to use (default: depth_fs.png = FoundationStereo)")
    args = ap.parse_args()

    exp   = Path(args.exp_dir)
    seg   = Path(args.seg_dir)
    out   = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rgb_arr  = np.array(Image.open(exp / "inputs" / "rgb.png").convert("RGB"))
    K        = np.loadtxt(exp / "inputs" / "cam_K.txt").reshape(3, 3)

    depth_raw = np.array(Image.open(exp / "inputs" / args.depth_file))
    print(f"[sam3d] depth dtype={depth_raw.dtype}  zeros={np.sum(depth_raw==0)} "
          f"({100*np.mean(depth_raw==0):.1f}%)")

    # 16-bit mm → float32 m
    if depth_raw.dtype == np.uint16:
        depth_m = depth_raw.astype(np.float32) / 1000.0
    else:
        depth_m = depth_raw.astype(np.float32)

    # Fill remaining holes (zeros) with median valid depth so pointmap is finite everywhere.
    # FoundationStereo typically has ~4.5% zeros; SAM3D's normaliser crashes on NaN/inf.
    valid_mask = depth_m > 0
    median_d   = float(np.median(depth_m[valid_mask]))
    depth_safe = depth_m.copy()
    depth_safe[~valid_mask] = median_d
    print(f"[sam3d] depth range after fill: [{depth_safe.min():.3f}, {depth_safe.max():.3f}] m  "
          f"median={median_d:.3f} m")

    # Full-scene pointmap tensor (H×W×3) on CUDA — model uses this for metric scale reference
    pointmap_np     = depth_to_pointmap(depth_safe, K)
    pointmap_tensor = torch.from_numpy(pointmap_np).float().cuda()

    config_path = "checkpoints/hf/pipeline.yaml"   # relative to sam-3d-objects/ cwd
    print(f"[sam3d] loading model from {config_path}")
    inference = Inference(config_path, compile=False)

    # Monkey-patch normaliser to avoid crash on empty mask (same as run_on_my_data.py)
    preprocessor = inference._pipeline.ss_preprocessor
    normaliser   = preprocessor.pointmap_normalizer
    normaliser.normalize = _make_safe_normalize(normaliser.normalize)
    print("[sam3d] safe normaliser patch applied")

    # Patch: use pytorch3d rendering engine (nvdiffrast not installed in sam3d-objects env)
    if hasattr(inference._pipeline, 'rendering_engine'):
        inference._pipeline.rendering_engine = 'pytorch3d'
        print("[sam3d] rendering_engine → pytorch3d")

    mask_files = sorted(seg.glob("mask_*.png"))
    if not mask_files:
        raise FileNotFoundError(f"No mask_*.png in {seg}")

    for mp in mask_files:
        slug = mp.stem[len("mask_"):]
        print(f"\n[sam3d] === {slug} ===")

        mask_raw = np.array(Image.open(mp).convert("L"))
        mask     = mask_raw > 128

        n_valid = int((mask & (depth_m > 0)).sum())
        print(f"[sam3d] mask px={mask.sum()}  valid depth px={n_valid}")
        d_obj = depth_m[mask & (depth_m > 0)]
        if len(d_obj):
            print(f"[sam3d] depth in mask: [{d_obj.min():.3f}, {d_obj.max():.3f}] m  "
                  f"mean={d_obj.mean():.3f}  Z-span={d_obj.max()-d_obj.min():.4f} m")

        # Run SAM3D with full-scene pointmap + per-object mask.
        # Call _pipeline.run() directly (not inference.__call__) to enable mesh decoder.
        # inference.__call__ hardcodes with_mesh_postprocess=False; direct call allows True.
        image_rgba = inference.merge_mask_to_rgba(rgb_arr, mask)
        output = inference._pipeline.run(
            image_rgba, None, seed=42,
            stage1_only=False,
            with_mesh_postprocess=False,  # True needs nvdiffrast (_fill_holes); False gives raw mesh
            with_texture_baking=False,
            use_vertex_color=True,
            stage1_inference_steps=None,
            pointmap=pointmap_tensor,
        )

        raw_ply = out / f"{slug}_raw.ply"
        if "gs" in output and output["gs"] is not None:
            output["gs"].save_ply(str(raw_ply))
            print(f"[sam3d] raw PLY → {raw_ply}")
        else:
            print("[sam3d] no Gaussian output")

        # GLB from mesh decoder is in canonical/normalized space.
        # Apply output["scale"] (scalar, m) to get metric dimensions.
        # Keep centered at origin — FP register() needs canonical mesh.
        if "glb" in output and output["glb"] is not None:
            import trimesh as tm
            glb_raw = output["glb"]
            mesh_parts = list(glb_raw.geometry.values()) if isinstance(glb_raw, tm.Scene) else [glb_raw]
            merged = tm.util.concatenate(mesh_parts)
            sc_val = float(output["scale"][0, 0].cpu().numpy())
            merged.vertices *= sc_val
            merged.vertices -= merged.centroid
            metric_glb_path = out / f"{slug}_metric_fp.glb"
            merged.export(str(metric_glb_path))
            e = merged.bounding_box.extents * 100
            print(f"[sam3d] metric FP GLB: {metric_glb_path}")
            print(f"[sam3d] metric GLB bbox (cm): {np.round(e,1).tolist()}  max_dim={e.max():.1f} cm")
        else:
            print("[sam3d] no mesh/glb output")

        # make_scene applies output["scale"], ["rotation"], ["translation"]
        # to move Gaussians from canonical model space to metric camera frame.
        output_copy  = deepcopy(output)
        scene_gs     = make_scene(output_copy)
        metric_ply   = out / f"{slug}_metric.ply"
        scene_gs.save_ply(str(metric_ply))
        print(f"[sam3d] metric PLY → {metric_ply}")

        # Report scale factor and bbox
        sc = output["scale"].cpu().numpy()
        tr = output["translation"].cpu().numpy()
        print(f"[sam3d] scale={sc}  translation={tr}")
        np.savetxt(str(out / f"{slug}_scale.txt"), sc)

        # Load metric PLY and report bbox
        import trimesh
        try:
            m = trimesh.load(str(metric_ply))
            if isinstance(m, trimesh.Scene):
                pts = np.concatenate([v.vertices for v in m.geometry.values()])
            else:
                pts = m.vertices
            ext = (pts.max(0) - pts.min(0)) * 100
            print(f"[sam3d] metric bbox (cm): {np.round(ext, 1).tolist()}  max_dim={ext.max():.1f} cm")
        except Exception as e:
            # PLY from Gaussians may not be standard mesh — try loading as pointcloud
            import open3d as o3d
            pcd = o3d.io.read_point_cloud(str(metric_ply))
            pts = np.asarray(pcd.points)
            ext = (pts.max(0) - pts.min(0)) * 100
            print(f"[sam3d] metric bbox (cm) via o3d: {np.round(ext, 1).tolist()}  max_dim={ext.max():.1f} cm")

    print("\n[sam3d] Done.")

if __name__ == "__main__":
    main()

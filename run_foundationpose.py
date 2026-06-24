#!/usr/bin/env python3
"""
run_foundationpose.py — FoundationPose per-object localization.

Mirrors run_demo.py logic (SceneComplete FoundationPose) but avoids the
demo_data package import that breaks when demo data is not installed.
Imports directly from sys.path so it works in 'foundationpose' conda env.

Per object:
  1. Loads mesh (GLB -> concat if Scene)
  2. Builds YcbineoatReader-compatible depth/mask from our inputs
  3. Calls est.register() -> T_cam_obj (4x4)
  4. Saves {debug_dir}/ob_in_cam/{slug}.txt  and  {debug_dir}/aligned_meshes/{slug}_aligned.glb

The FoundationPose module path defaults to
  {perception_ws}/SceneComplete/scenecomplete/modules/FoundationPose
and can be overridden with PERCEPTION_FP_MODULE (see perception/config.py).
"""
import argparse
import glob
import logging
import os
import sys

import cv2
import numpy as np
import trimesh

# ---- Import FoundationPose directly (avoids demo_data install requirement) ----
FP_DIR = os.environ.get("PERCEPTION_FP_MODULE",
    os.path.expanduser("~/perception_ws/SceneComplete/scenecomplete/modules/FoundationPose"))
sys.path.insert(0, FP_DIR)
# These names match what run_demo.py does after 'from estimater import *'
import nvdiffrast.torch as dr
from estimater import (
    FoundationPose,
    PoseRefinePredictor,
    ScorePredictor,
    set_logging_format,
    set_seed,
)

logging.basicConfig(level=logging.INFO, format='[FP] %(message)s')

def load_mesh(glb_path):
    """Load GLB; if trimesh.Scene merge into single Trimesh."""
    s = trimesh.load(glb_path)
    return trimesh.util.concatenate(list(s.geometry.values())) \
           if isinstance(s, trimesh.Scene) else s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh_dir",        required=True)
    ap.add_argument("--mask_dir",        required=True)
    ap.add_argument("--rgb_path",        required=True)
    ap.add_argument("--depth_path",      required=True)
    ap.add_argument("--K_path",          required=True)
    ap.add_argument("--debug_dir",       required=True)
    ap.add_argument("--est_refine_iter", type=int, default=15)
    ap.add_argument("--debug",           type=int, default=2)
    args = ap.parse_args()

    os.system(f"rm -rf {args.debug_dir}/track_vis {args.debug_dir}/ob_in_cam "
              f"{args.debug_dir}/aligned_meshes")
    out_aln  = os.path.join(args.debug_dir, "aligned_meshes")
    out_obin = os.path.join(args.debug_dir, "ob_in_cam")
    for d in [out_aln, out_obin, f"{args.debug_dir}/track_vis"]:
        os.makedirs(d, exist_ok=True)

    set_logging_format()
    set_seed(0)

    # Camera intrinsics
    K = np.loadtxt(args.K_path).reshape(3, 3).astype(np.float64)

    # RGB (uint8, H×W×3)
    import imageio
    color = imageio.imread(args.rgb_path)[..., :3]   # drop alpha if any

    # Depth 16-bit mm → float32 m; 0 stays 0 (invalid)
    depth = cv2.imread(args.depth_path, cv2.IMREAD_ANYDEPTH).astype(np.float32) / 1e3

    # Shared FP resources — init once, reuse across objects
    scorer  = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx   = dr.RasterizeCudaContext()

    mesh_files = sorted(glob.glob(os.path.join(args.mesh_dir, "*_true_metric.glb")))
    logging.info(f"{len(mesh_files)} meshes")

    results = {}
    for mesh_path in mesh_files:
        slug = os.path.basename(mesh_path).replace("_true_metric.glb", "")
        mask_path = os.path.join(args.mask_dir, f"mask_{slug}.png")
        if not os.path.exists(mask_path):
            logging.warning(f"No mask for '{slug}', skipping")
            continue

        logging.info(f"\n{'='*55}\n  {slug}\n{'='*55}")

        mesh = load_mesh(mesh_path)

        # Build oriented bbox (same as run_demo.py)
        import trimesh as tm
        to_origin, extents = tm.bounds.oriented_bounds(mesh)
        bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2, 3)

        # FP register() expects a canonical mesh centered at origin.
        # Apply oriented_bounds to_origin before registration.
        mesh.apply_transform(to_origin)

        # Mask: bool H×W
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        ob_mask  = mask_img > 128

        # Per-object estimator (same as run_demo.py, shared scorer/refiner/glctx)
        est = FoundationPose(
            model_pts     = mesh.vertices,
            model_normals = mesh.vertex_normals,
            mesh          = mesh,
            scorer        = scorer,
            refiner       = refiner,
            glctx         = glctx,
            debug         = args.debug,
            debug_dir     = args.debug_dir,
        )

        pose = est.register(
            K         = K,
            rgb       = color,
            depth     = depth,
            ob_mask   = ob_mask,
            iteration = args.est_refine_iter,
        )   # (4,4) T_cam_obj

        # Save pose
        pose_path = os.path.join(out_obin, f"{slug}.txt")
        np.savetxt(pose_path, pose.reshape(4, 4))

        # Aligned mesh in camera frame: center same as FP saw, then apply pose.
        mesh_out = load_mesh(mesh_path)
        mesh_out.apply_transform(to_origin)   # center first (same as what FP saw)
        mesh_out.apply_transform(pose)         # then apply FP pose → camera frame
        aln_path = os.path.join(out_aln, f"{slug}_aligned.glb")
        mesh_out.export(aln_path)

        t = pose[:3, 3]
        logging.info(f"  xyz=({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}) m")
        results[slug] = pose

    print(f"\n{'='*60}")
    print(f"FoundationPose DONE — {len(results)}/{len(mesh_files)} localized")
    for slug, pose in results.items():
        t = pose[:3, 3]
        print(f"  {slug:42s}  xyz=({t[0]:.3f},{t[1]:.3f},{t[2]:.3f}) m")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()

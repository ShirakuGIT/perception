"""Unified single-segmentation runner — two localization modes, ONE shared mask set.

ONE SAM3 segmentation -> CLIP/Hungarian names -> mask_{slug}.png (the label-verified shared masks)
feed BOTH localization AND grasps, so cuTAMP never misassociates (same slug everywhere):

  localize-mode=known-mesh : SAM3 mask -> FoundationPose(cached CAD mesh)         (reliable, demo)
  localize-mode=reconstruct: SAM3 mask -> SAM3D recon -> FoundationPose            (novel objects)
  localize-mode=none       : skip localization (grasps only)
  grasp (both)             : CapGrasp or GraspGen top-down on the REAL cloud
  -> unified_manifest {slug: name, T_cam_obj, n_grasps}

Slugs are aligned to the workstation mesh_cache (ritz_crackers_box, pocky_box, ...) so known-mesh
localization finds each object's CAD mesh. Reuses existing seg/grasp artifacts in the capture dir.

Usage:
  python grasp/run_unified.py --cap captures/<dir> --localize-mode known-mesh|reconstruct|none
                               [--grasp-method capgrasp|graspgen]
                               [--scene scene.yaml] [--config config.yaml]
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from perception.config import Config, Scene, load_config, load_scene

def sh(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check)

def slugify(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", required=True)
    ap.add_argument("--localize-mode", choices=["known-mesh", "reconstruct", "none"], default="known-mesh")
    ap.add_argument("--grasp-method", choices=["capgrasp", "graspgen"], default="capgrasp")
    ap.add_argument("--score-thresh", type=float, default=0.5)
    ap.add_argument("--scene", default=None, help="path to scene.yaml (overrides search)")
    ap.add_argument("--config", default=None, help="path to config.yaml (overrides search)")
    args = ap.parse_args()
    cap = Path(args.cap).resolve()
    grasp_dir = _HERE

    cfg = load_config(args.config)
    scene = load_scene(args.scene, cap_dir=str(cap))
    if not scene.known_names:
        ap.error("scene.yaml has no known_names — pass --scene or set $PERCEPTION_SCENE")

    WS = cfg.workstation.host
    WS_ROOT = cfg.paths.perception_ws
    CONDA = cfg.paths.conda
    SAM3_PY = f"~/miniconda3/envs/{cfg.conda_envs.sam3}/bin/python"
    SAM3D_SCRIPT = f"{cfg.paths.sam3d}/run_sam3d_foundationstereo.py"
    SAM3D_CWD = cfg.paths.sam3d
    FP_SCRIPT = cfg.paths.run_fp
    FP_CWD = cfg.paths.foundation_pose_repo
    MESH_CACHE = f"{WS_ROOT}/mesh_cache"
    RUNS_ROOT = f"{WS_ROOT}/unified_runs"
    EXP = f"{RUNS_ROOT}/{cap.name}"
    out = cap/"perception"; out.mkdir(exist_ok=True)

    # ---- re-run CLIP naming with cache-aligned names (reuse masks/grasps) ----
    (cap/"_known.json").write_text(json.dumps(scene.known_names))
    sh(f"ssh {WS} 'mkdir -p {cfg.workstation.remote_tmp}'")
    sh(f"scp {cap}/_known.json {cap}/keep_order.json {cap}/rgb.png {cap}/sam3_generic.npz "
       f"{grasp_dir}/ws_clip_name.py {WS}:{cfg.workstation.remote_tmp}/")
    sh(f"ssh {WS} 'cd {cfg.workstation.remote_tmp} && {SAM3_PY} ws_clip_name.py --rgb rgb.png "
       f"--masks sam3_generic.npz --names-json _known.json --keep-order-json keep_order.json "
       f"--out-json clip_names.json --reject -1'")
    sh(f"scp {WS}:{cfg.workstation.remote_tmp}/clip_names.json {cap}/")

    masks = np.load(cap/"sam3_generic.npz", allow_object=True)["masks"]
    keep = json.loads((cap/"keep_order.json").read_text())
    names = [o["name"] for o in json.loads((cap/"clip_names.json").read_text())]
    slugs = [slugify(n) for n in names]

    # ---- export the SHARED label-verified mask set: mask_{slug}.png ----
    seg = cap/"segmentation"
    sh(f"rm -rf {seg}; mkdir -p {seg}", check=False)
    import imageio.v2 as iio
    for i, mi in enumerate(keep):
        if names[i] == "unknown":
            continue
        iio.imwrite(seg/f"mask_{slugs[i]}.png", (masks[mi] > 0).astype(np.uint8)*255)
    print(f"[unified] {len(list(seg.glob('mask_*.png')))} shared masks -> {seg}")

    # ---- grasps_ext[slug] from refined grasp backend (real cloud), score-thresholded ----
    refined_npz_name = "capgrasp_refined.npz" if args.grasp_method == "capgrasp" else "graspgen_out.npz"
    refined_npz = cap / refined_npz_name
    if not refined_npz.exists():
        # Run the grasp backend on the existing instance_clouds.npz
        if args.grasp_method == "capgrasp":
            sh(f"scp {cap}/instance_clouds.npz {grasp_dir}/ws_capgrasp_refine.py {WS}:{cfg.workstation.remote_tmp}/")
            sh(f"ssh {WS} 'cd {cfg.workstation.remote_tmp} && ~/miniconda3/envs/{cfg.conda_envs.graspgen}/bin/python "
               f"ws_capgrasp_refine.py --in-npz instance_clouds.npz --out-npz capgrasp_refined.npz'")
            sh(f"scp {WS}:{cfg.workstation.remote_tmp}/capgrasp_refined.npz {refined_npz}")
        else:
            sh(f"scp {cap}/instance_clouds.npz {grasp_dir}/ws_graspgen_infer.py {WS}:{cfg.workstation.remote_tmp}/")
            sh(f"ssh {WS} 'cd {cfg.workstation.remote_tmp} && PERCEPTION_GRASPGEN_ROOT={cfg.paths.graspgen_root} "
               f"PERCEPTION_GRASPGEN_CFG={cfg.paths.graspgen_cfg} "
               f"~/miniconda3/envs/{cfg.conda_envs.graspgen}/bin/python "
               f"ws_graspgen_infer.py --in-npz instance_clouds.npz --out-npz graspgen_out.npz'")
            sh(f"scp {WS}:{cfg.workstation.remote_tmp}/graspgen_out.npz {refined_npz}")

    ref = np.load(refined_npz, allow_object=True)
    grasp_counts = {}
    gx = {}
    for i in range(int(ref["n_inst"][0])):
        if f"inst{i}_grasps" not in ref or names[i] == "unknown":
            continue
        g, c = ref[f"inst{i}_grasps"], ref[f"inst{i}_conf"]
        k = c >= args.score_thresh
        if k.sum() < 5:
            k = np.argsort(-c)[:min(15, len(c))]
        sl = slugs[i]
        gx[f"{sl}__poses"] = g[k]; gx[f"{sl}__conf"] = c[k]
        grasp_counts[sl] = int(k.sum() if hasattr(k, "sum") else len(k))
    np.savez_compressed(cap/"grasps_ext.npz", names=np.array(list(grasp_counts.keys()), dtype=object), **gx)
    np.savez_compressed(out/"grasps_ext.npz", names=np.array(list(grasp_counts.keys()), dtype=object), **gx)

    # ---- localization ----
    pose_by_slug = {}
    if args.localize_mode != "none":
        ck = json.loads((cap/"cam_K.json").read_text())
        (cap/"_cam_K.txt").write_text(f"{ck['fx']} 0 {ck['cx']}\n0 {ck['fy']} {ck['cy']}\n0 0 1\n")
        sh(f"ssh {WS} 'rm -rf {EXP}; mkdir -p {EXP}/inputs {EXP}/segmentation {EXP}/meshes {EXP}/recon {EXP}/fp'")
        sh(f"scp {cap}/depth_fs.png {cap}/rgb.png {WS}:{EXP}/inputs/")
        sh(f"scp {cap}/_cam_K.txt {WS}:{EXP}/inputs/cam_K.txt")
        sh(f"scp {seg}/mask_*.png {WS}:{EXP}/segmentation/")
        present = [slugs[i] for i in range(len(keep)) if names[i] != "unknown"]

        if args.localize_mode == "known-mesh":
            for s in present:
                sh(f"ssh {WS} 'test -f {MESH_CACHE}/{s}/mesh.glb && "
                   f"cp {MESH_CACHE}/{s}/mesh.glb {EXP}/meshes/{s}_true_metric.glb || "
                   f"echo MISSING_MESH {s}'", check=False)
        else:  # reconstruct
            sh(f"ssh {WS} 'cd {SAM3D_CWD} && {CONDA} run -n {cfg.conda_envs.sam3d_objects} python {SAM3D_SCRIPT} "
               f"--exp-dir {EXP} --seg-dir {EXP}/segmentation --out-dir {EXP}/recon --depth-file depth_fs.png'")
            for s in present:
                sh(f"ssh {WS} 'test -f {EXP}/recon/{s}_metric_fp.glb && "
                   f"cp {EXP}/recon/{s}_metric_fp.glb {EXP}/meshes/{s}_true_metric.glb || "
                   f"echo NO_RECON {s}'", check=False)

        sh(f"ssh {WS} 'cd {FP_CWD} && {CONDA} run -n {cfg.conda_envs.foundationpose} python {FP_SCRIPT} "
           f"--mesh_dir {EXP}/meshes --mask_dir {EXP}/segmentation "
           f"--rgb_path {EXP}/inputs/rgb.png --depth_path {EXP}/inputs/depth_fs.png "
           f"--K_path {EXP}/inputs/cam_K.txt --debug_dir {EXP}/fp --est_refine_iter 15 --debug 2'", check=False)
        for sub, dst in [("fp/ob_in_cam", "poses"), ("fp/aligned_meshes", "aligned_meshes"),
                         ("fp/track_vis", "track_vis"), ("recon", "recon_meshes")]:
            sh(f"rm -rf {out}/{dst}; scp -r {WS}:{EXP}/{sub} {out}/{dst}", check=False)
        sh(f"cp -r {seg} {out}/masks 2>/dev/null", check=False)
        obin = out/"poses"
        if obin.exists():
            for f in obin.glob("*.txt"):
                pose_by_slug[f.stem] = np.loadtxt(f).reshape(4, 4)
        if (out/"aligned_meshes").exists():
            sh(f"{sys.executable} {grasp_dir/'draw_pose_boxes.py'} --cap {cap} "
               f"--mesh-dir perception/aligned_meshes", check=False)
            sh(f"{sys.executable} {grasp_dir/'render_camview_splat.py'} --cap {cap} "
               f"--mesh-dir perception/aligned_meshes --bg gray", check=False)

    # ---- unified manifest ----
    print(f"\n========= UNIFIED RESULT (mode={args.localize_mode}; shared mask id = slug) =========")
    print(f"{'slug':30s} {'name':26s} {'grasps':>7s} {'localized':>10s}  t_cam(m)")
    manifest = []
    for i in range(len(keep)):
        if names[i] == "unknown":
            continue
        sl = slugs[i]; T = pose_by_slug.get(sl); ng = grasp_counts.get(sl, 0)
        tloc = f"({T[0,3]:.3f},{T[1,3]:.3f},{T[2,3]:.3f})" if T is not None else "—"
        print(f"{sl:30s} {names[i]:26s} {ng:7d} {('yes' if T is not None else 'no'):>10s}  {tloc}")
        manifest.append({"slug": sl, "name": names[i], "n_grasps": ng,
                         "localized": T is not None, "T_cam_obj": T.tolist() if T is not None else None})
    (out/f"manifest_{args.localize_mode}.json").write_text(json.dumps(manifest, indent=2))
    print(f"[unified] neat bundle -> {out}/  (poses/ aligned_meshes/ recon_meshes/ track_vis/ masks/ grasps_ext.npz manifest)")
    print(f"\n[unified] {sum(m['localized'] for m in manifest)}/{len(manifest)} localized, "
          f"{sum(m['n_grasps']>0 for m in manifest)}/{len(manifest)} with grasps "
          f"-> unified_manifest_{args.localize_mode}.json")

if __name__ == "__main__":
    main()

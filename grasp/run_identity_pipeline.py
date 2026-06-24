"""Single-identity grasp pipeline — orchestrator.

Ties together the proven components into one run. Identity is computed ONCE (SAM3 mask id) and
propagated; names attached once (CLIP + Hungarian over the known closed set); grasps come 100%
from the REAL FoundationStereo cloud (never the reconstructed mesh) -> misbind structurally
impossible, sim2real-safe.

Stages (laptop orchestrates; GPU stages run on the workstation via ssh-exec — no tunnel):
  1. FoundationStereo refine depth          (grasp/foundation_stereo.py, WS)
  2. SAM3 generic segmentation              (grasp/ws_sam3_masks.py, WS sam3 env)   -> masks (WHERE)
  3. crop scene cloud per mask              (grasp/build_instance_clouds_sam.py)    -> per-id clouds
  4. CLIP + Hungarian naming, closed set    (grasp/ws_clip_name.py, WS sam3 env)    -> id->name (WHAT)
  5. Grasp generation, top-down on REAL cloud:
       --grasp-method capgrasp (default): CapGrasp + 20-step refine   (ws_capgrasp_refine.py, WS)
       --grasp-method graspgen : GraspGen object-centric              (ws_graspgen_infer.py, WS)
  6. threshold + assemble grasps_ext[name]
  7. render (optional)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from perception.config import Config, load_config, load_scene
from perception.logging import configure_logger, get_logger

log = get_logger(__name__)


def _sh(cfg, cmd, **kw):
    log.info("$ %s", cmd[:200] if len(cmd) > 200 else cmd)
    return subprocess.run(cmd, shell=True, check=True, **kw)


def _scp_to_ws(cfg: Config, *paths):
    _sh(cfg, f"scp {' '.join(str(p) for p in paths)} {cfg.workstation.host}:{cfg.workstation.remote_tmp}/")


def _scp_from_ws(cfg: Config, name, dst):
    _sh(cfg, f"scp {cfg.workstation.host}:{cfg.workstation.remote_tmp}/{name} {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", required=True)
    ap.add_argument("--skip-fs", action="store_true", help="reuse existing depth_fs.png")
    ap.add_argument("--score-thresh", type=float, default=0.5)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--grasp-method", choices=["capgrasp", "graspgen"], default="capgrasp")
    ap.add_argument("--scene", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cap = Path(args.cap).resolve()
    grasp_dir = _HERE

    cfg = load_config(args.config)
    configure_logger(cfg.logging.level, cfg.logging.file)

    scene = load_scene(args.scene, cap_dir=str(cap))
    if not scene.known_names:
        ap.error("scene.yaml has no known_names")
    if not scene.generic_prompts:
        scene.generic_prompts = ["box", "can", "bottle"]

    ws = cfg.workstation.host
    rtmp = cfg.workstation.remote_tmp
    sam3_py = f"~/miniconda3/envs/{cfg.conda_envs.sam3}/bin/python"
    gg_py = f"~/miniconda3/envs/{cfg.conda_envs.graspgen}/bin/python"

    _sh(cfg, f"ssh {ws} 'mkdir -p {rtmp}'")

    # 1. FoundationStereo
    if not args.skip_fs:
        from foundation_stereo import run_foundation_stereo as _rfs
        _rfs(cap, cfg=cfg)

    # 2. SAM3 generic masks (WHERE)
    (cap/"_prompts.json").write_text(json.dumps(scene.generic_prompts))
    _scp_to_ws(cfg, cap/"_prompts.json", grasp_dir/"ws_sam3_masks.py", cap/"rgb.png")
    _sh(cfg, f"ssh {ws} 'cd {rtmp} && {sam3_py} ws_sam3_masks.py --rgb rgb.png "
        f"--prompts-json _prompts.json --out-npz sam3_generic.npz --keep-all'")
    _scp_from_ws(cfg, "sam3_generic.npz", cap)

    # 3. crop per mask
    _sh(cfg, f"{sys.executable} {grasp_dir/'build_instance_clouds_sam.py'} --cap {cap}")

    # 4. CLIP + Hungarian naming (WHAT)
    (cap/"_known.json").write_text(json.dumps(scene.known_names))
    _scp_to_ws(cfg, cap/"_known.json", cap/"keep_order.json", grasp_dir/"ws_clip_name.py")
    _sh(cfg, f"ssh {ws} 'cd {rtmp} && {sam3_py} ws_clip_name.py --rgb rgb.png --masks sam3_generic.npz "
        f"--names-json _known.json --keep-order-json keep_order.json --out-json clip_names.json --reject -1'")
    _scp_from_ws(cfg, "clip_names.json", cap)

    # 5. Grasp generation
    if args.grasp_method == "capgrasp":
        _scp_to_ws(cfg, cap/"instance_clouds.npz", grasp_dir/"ws_capgrasp_refine.py")
        _sh(cfg, f"ssh {ws} 'cd {rtmp} && {gg_py} ws_capgrasp_refine.py "
            f"--in-npz instance_clouds.npz --out-npz capgrasp_refined.npz'")
        _scp_from_ws(cfg, "capgrasp_refined.npz", cap)
        refined_npz = cap / "capgrasp_refined.npz"
    else:
        _scp_to_ws(cfg, cap/"instance_clouds.npz", grasp_dir/"ws_graspgen_infer.py")
        _sh(cfg, f"ssh {ws} 'cd {rtmp} && PERCEPTION_GRASPGEN_ROOT={cfg.paths.graspgen_root} "
            f"PERCEPTION_GRASPGEN_CFG={cfg.paths.graspgen_cfg} "
            f"{gg_py} ws_graspgen_infer.py --in-npz instance_clouds.npz --out-npz capgrasp_refined.npz'")
        _scp_from_ws(cfg, "capgrasp_refined.npz", cap)
        refined_npz = cap / "capgrasp_refined.npz"

    # 6. threshold + assemble
    ref = np.load(refined_npz, allow_pickle=True)
    names = [o["name"] for o in json.loads((cap/"clip_names.json").read_text())]
    grasps_ext = {}
    n = int(ref["n_inst"][0])
    for i in range(n):
        if f"inst{i}_grasps" not in ref:
            continue
        g, c = ref[f"inst{i}_grasps"], ref[f"inst{i}_conf"]
        keep = c >= args.score_thresh
        if keep.sum() < 5:
            keep = np.argsort(-c)[:min(15, len(c))]
        name = names[i] if i < len(names) else f"unknown_{i}"
        if name == "unknown":
            continue
        order = np.argsort(-c[keep])
        grasps_ext[name] = {"poses": g[keep][order].astype(np.float32),
                            "confidences": c[keep][order].astype(np.float32)}
        log.info("grasps_ext['%s'] = %d grasps (best %.2f)", name,
                 len(grasps_ext[name]["poses"]), float(c.max()))
    np.savez_compressed(cap/"grasps_ext.npz",
                        **{f"{k}__poses": v["poses"] for k, v in grasps_ext.items()},
                        **{f"{k}__conf": v["confidences"] for k, v in grasps_ext.items()},
                        names=np.array(list(grasps_ext.keys()), dtype=object))
    log.info("Wrote %s — %d named objects", cap/"grasps_ext.npz", len(grasps_ext))

    if args.render:
        np.savez_compressed(cap/"_render_grasps.npz",
                            n_inst=np.array([n]),
                            **{f"inst{i}_grasps": grasps_ext[names[i]]["poses"]
                               for i in range(n) if i < len(names) and names[i] in grasps_ext},
                            **{f"inst{i}_conf": grasps_ext[names[i]]["confidences"]
                               for i in range(n) if i < len(names) and names[i] in grasps_ext})
        _sh(cfg, f"{sys.executable} {grasp_dir/'render_graspgen.py'} --cap {cap} "
            f"--grasps _render_grasps.npz --tag identity_pipeline --per-inst 10")

    log.info("DONE.")


if __name__ == "__main__":
    main()


"""pipeline.py — Orchestrates the 4-step perception pipeline.

Steps (each in its own conda env via subprocess):

0. FoundationStereo depth     (foundation_stereo)-> inputs/depth_fs.png
1. SAM3 segmentation          (sam3 env)         -> mask_{slug}.png
2+3. SAM3D reconstruction     (sam3d-objects)    -> {slug}_metric_fp.glb (canonical, metric)
4. FoundationPose localization (foundationpose)   -> aligned.glb and ob_in_cam/*.txt (T_cam_obj 4x4)

Steps 2+3 replaced FastSAM3D + HFER: FastSAM3D gave 25% scale underestimate (10.1cm vs 13.5cm
real); SAM3D + FoundationStereo gives <1% scale error via use_scene_scale=True + full
FoundationStereo pointmap. Prompts MUST be color+shape (e.g. "black spray can", not brands).

All experiment data lives in: {perception_ws}/experiments/{exp_id}/::

  inputs/           rgb.png, depth_hw.png, depth_fs.png, depth.png, cam_K.txt
  robot_state.json
  segmentation/     mask_*.png
  recon_sam3d/      {slug}_metric_fp.glb, {slug}_metric.ply, {slug}_raw.ply
  reconstruction/   objects/*_true_metric.glb
  aligned_meshes/   *_aligned.glb
  ob_in_cam/        *.txt  (T_cam_obj 4x4 matrices)

Existing third-party repos on the workstation are NEVER modified; called as subprocess.
Deployment-specific paths/conda envs/GPU env come from perception.config (config.yaml + env).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perception.config import Config, load_config
from perception.config import conda_run as _conda_run
from perception.config import gpu_env as _gpu_env
from perception.logging import configure_logger, get_logger

log = get_logger(__name__)
STEPS = Path(__file__).parent / "steps"


def _slug(prompt: str) -> str:
    return prompt.strip().lower().replace(" ", "_").replace("/", "_").replace("-", "_")


def _conda(cfg: Config, env_name: str, *cmd, cwd: Path | None = None):
    """Run a command in a conda env, capturing full stdout/stderr on failure."""
    full = _conda_run(cfg, env_name, *cmd)
    label = Path(str(cmd[1])).name if len(cmd) > 1 else str(cmd[0])
    env_name_resolved = getattr(cfg.conda_envs, env_name)
    log.info("[conda:%s] %s ...", env_name_resolved, label)
    result = subprocess.run(
        full, cwd=str(cwd) if cwd else None,
        env=_gpu_env(cfg),
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        # Write full output to a temp file for debugging
        tmp = Path(tempfile.mktemp(suffix=f"_{label}.log"))
        tmp.write_text(
            f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
        )
        log.error("[conda:%s] %s FAILED (exit=%d). Full output: %s",
                  env_name_resolved, label, result.returncode, tmp)
        # Include the last 2KB of stderr in the exception for quick diagnosis
        tail = result.stderr[-2048:] if result.stderr else "(no stderr)"
        raise subprocess.CalledProcessError(
            result.returncode, full,
            output=f"Exit {result.returncode}. Last stderr:\n{tail}\n\nFull log: {tmp}",
        )
    return result


def _cam_k_json_to_txt(cam_k_bytes: bytes, out_path: Path):
    """Convert cam_K.json -> 3x3 matrix txt for existing scripts."""
    k = json.loads(cam_k_bytes.decode())
    out_path.write_text(
        f"{k['fx']}  0.0  {k['cx']}\n"
        f"0.0  {k['fy']}  {k['cy']}\n"
        f"0.0  0.0  1.0\n"
    )



# Main pipeline

def run_pipeline(
    rgb_b:        bytes,
    depth_b:      bytes,
    cam_k_b:      bytes,
    robot_state:  dict,
    prompts:      list[str],
    ir_left_b:    bytes | None = None,
    ir_right_b:   bytes | None = None,
    ir_k_b:       bytes | None = None,
    cfg:          Config | None = None,
) -> tuple[str, list[str]]:
    """Run full perception pipeline. Returns (exp_id, object_name_list)."""
    cfg = cfg or load_config()
    configure_logger(cfg.logging.level, cfg.logging.file)

    exp_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp    = Path(cfg.paths.perception_ws) / "experiments" / exp_id
    inp    = exp / "inputs"
    seg    = exp / "segmentation"
    recon  = exp / "reconstruction"
    aln    = exp / "aligned_meshes"
    obin   = exp / "ob_in_cam"

    for d in [inp, seg, recon / "objects", aln, obin]:
        d.mkdir(parents=True, exist_ok=True)

    (inp / "rgb.png").write_bytes(rgb_b)
    (inp / "depth_hw.png").write_bytes(depth_b)
    _cam_k_json_to_txt(cam_k_b, inp / "cam_K.txt")
    (exp / "robot_state.json").write_text(json.dumps(robot_state, indent=2))

    has_ir = all(x is not None for x in [ir_left_b, ir_right_b, ir_k_b])
    if has_ir:
        (inp / "ir_left.png").write_bytes(ir_left_b)
        (inp / "ir_right.png").write_bytes(ir_right_b)
        (inp / "ir_K.txt").write_bytes(ir_k_b)
        (inp / "cam_K.json").write_bytes(cam_k_b)

    slugs   = [_slug(p) for p in prompts]
    pr_file = inp / "prompts.json"
    pr_file.write_text(json.dumps(list(zip(prompts, slugs))))

    log.info("=== %s ===", exp_id)
    log.info("prompts=%s, slugs=%s", prompts, slugs)

    # Step 0: FoundationStereo depth
    fs_ckpt = Path(cfg.paths.fs_ckpt)
    fs_cwd  = Path(cfg.paths.foundation_stereo)
    depth_path = inp / "depth_hw.png"
    if has_ir and fs_ckpt.exists():
        log.info("STEP 0/4 — FoundationStereo depth")
        fs_out = inp / "depth_fs.png"
        try:
            _conda(cfg, "foundation_stereo", "python", STEPS / "stereo_depth.py",
                   "--ir-left",    inp / "ir_left.png",
                   "--ir-right",   inp / "ir_right.png",
                   "--ir-K",       inp / "ir_K.txt",
                   "--cam-K",      inp / "cam_K.json",
                   "--out",        fs_out,
                   "--ckpt-dir",   fs_ckpt,
                   "--valid-iters","32",
                   cwd=fs_cwd)
            if fs_out.exists() and fs_out.stat().st_size > 1000:
                depth_path = fs_out
                log.info("STEP 0 — FoundationStereo active -> %s", fs_out.name)
            else:
                log.warning("STEP 0 — FS output empty, falling back to hardware depth")
        except subprocess.CalledProcessError as e:
            log.error("STEP 0 — FS FAILED: %s", e.output[:500] if hasattr(e, "output") else str(e))
        except Exception as e:
            log.error("STEP 0 — FS FAILED: %s", e)
    elif has_ir and not fs_ckpt.exists():
        log.warning("STEP 0 — IR pair present but FS weights missing at %s", fs_ckpt)
    else:
        log.info("STEP 0 — no IR pair, using hardware depth")

    depth_main = inp / "depth.png"
    shutil.copy(depth_path if depth_path != depth_main else (inp / "depth_hw.png"), depth_main)

    # Step 1: SAM3 segmentation
    log.info("STEP 1/4 — SAM3 segmentation")
    _conda(cfg, "sam3", "python", STEPS / "segment.py",
           "--rgb",      inp / "rgb.png",
           "--seg-dir",  seg,
           "--prompts",  pr_file)

    # Step 2+3: SAM3D + FoundationStereo reconstruction
    log.info("STEP 2+3/4 — SAM3D reconstruction")
    recon_sam3d = exp / "recon_sam3d"
    recon_sam3d.mkdir(parents=True, exist_ok=True)

    depth_file = depth_path.name
    sam3d_script = Path(cfg.paths.run_sam3d)
    _conda(cfg, "sam3d_objects", "python", sam3d_script,
           "--exp-dir",    exp,
           "--seg-dir",    seg,
           "--out-dir",    recon_sam3d,
           "--depth-file", depth_file,
           cwd=Path(cfg.paths.sam3d))

    for s in slugs:
        src = recon_sam3d / f"{s}_metric_fp.glb"
        dst = recon / "objects" / f"{s}_true_metric.glb"
        if src.exists():
            shutil.copy(src, dst)
            log.info("SAM3D mesh: %s -> objects/%s", s, dst.name)
        else:
            log.warning("SAM3D mesh not found for %s", s)

    # Step 4: FoundationPose
    log.info("STEP 4/4 — FoundationPose")
    fp_work = exp / "fp_work"
    _conda(cfg, "foundationpose", "python", cfg.paths.run_fp,
           "--mesh_dir",       recon / "objects",
           "--mask_dir",       seg,
           "--rgb_path",       inp / "rgb.png",
           "--depth_path",     inp / "depth.png",
           "--K_path",         inp / "cam_K.txt",
           "--debug_dir",      fp_work,
           "--est_refine_iter", "15",
           "--debug",          "2",
           cwd=Path(cfg.paths.foundation_pose_repo))

    for f in sorted((fp_work / "aligned_meshes").glob("*_aligned.glb")):
        shutil.copy(f, aln / f.name)
    for f in sorted((fp_work / "ob_in_cam").glob("*.txt")):
        shutil.copy(f, obin / f.name)

    names = [f.stem.replace("_aligned", "") for f in sorted(aln.glob("*_aligned.glb"))]
    log.info("=== DONE %s === objects: %s", exp_id, names)
    return exp_id, names

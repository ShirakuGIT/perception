#!/usr/bin/env python3
"""ab_grasp_compare.py — A/B comparison of CapGrasp vs GraspGen on the SAME capture.

Runs both grasp backends on the same instance_clouds.npz (same SAM masks, same CLIP names),
then compares metrics per object:
  - grasp count (above score threshold)
  - score distribution (median, mean, max)
  - top-down fraction (% of grasps within 20° of vertical — CapGrasp's design goal)
  - best grasp score

Outputs a comparison table + JSON to <cap>/ab_grasp_compare.{txt,json}.

Usage:
  python scripts/ab_grasp_compare.py --cap captures/<dir> [--score-thresh 0.5]
                                      [--config config.yaml] [--scene scene.yaml]
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "grasp"))
from perception.config import Config, load_config, load_scene


def sh(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, capture_output=True, text=True)


def run_grasp_backend(cfg: Config, method: str, cap: Path, grasp_dir: Path):
    """Run a grasp backend on the workstation via ssh-exec. Returns path to the output npz."""
    ws = cfg.workstation.host
    rtmp = cfg.workstation.remote_tmp
    gg_py = f"~/miniconda3/envs/{cfg.conda_envs.graspgen}/bin/python"
    out_name = f"{method}_out.npz"

    sh(f"scp {cap}/instance_clouds.npz {grasp_dir}/ws_{method}_refine.py "
       f"{grasp_dir}/ws_{('capgrasp_refine' if method == 'capgrasp' else 'graspgen_infer')}.py "
       f"{ws}:{rtmp}/ 2>/dev/null", check=False)

    script = "ws_capgrasp_refine.py" if method == "capgrasp" else "ws_graspgen_infer.py"
    sh(f"scp {grasp_dir}/{script} {ws}:{rtmp}/")

    env_prefix = ""
    if method == "graspgen":
        env_prefix = f"PERCEPTION_GRASPGEN_ROOT={cfg.paths.graspgen_root} "
        env_prefix += f"PERCEPTION_GRASPGEN_CFG={cfg.paths.graspgen_cfg} "
    if method == "capgrasp":
        env_prefix = f"PERCEPTION_CAPGRASP_CKPT={cfg.paths.capgrasp_ckpt} "

    sh(f"ssh {ws} 'cd {rtmp} && {env_prefix}{gg_py} {script} "
       f"--in-npz instance_clouds.npz --out-npz {out_name}'")

    out_local = cap / out_name
    sh(f"scp {ws}:{rtmp}/{out_name} {out_local}")
    return out_local


def topdown_fraction(poses):
    """Fraction of grasps whose approach axis is within 20° of [0,0,-1] (top-down).

    poses: (M,4,4) — the Z column is the approach axis.
    """
    if len(poses) == 0:
        return 0.0
    approach = poses[:, :3, 2]  # (M,3)
    norms = np.linalg.norm(approach, axis=1, keepdims=True)
    approach = approach / np.clip(norms, 1e-8, None)
    cos_angle = approach @ np.array([0.0, 0.0, -1.0])
    return float((cos_angle > np.cos(np.radians(20))).mean())


def analyze_grasps(npz_path, names, score_thresh):
    """Per-object grasp metrics from an npz file."""
    ref = np.load(npz_path, allow_pickle=True)
    n = int(ref["n_inst"][0])
    results = {}
    for i in range(n):
        key = f"inst{i}_grasps"
        if key not in ref:
            continue
        g, c = ref[key], ref[f"inst{i}_conf"]
        keep = c >= score_thresh
        if keep.sum() < 5:
            keep = np.argsort(-c)[:min(15, len(c))]
        name = names[i] if i < len(names) else f"unknown_{i}"
        if name == "unknown":
            continue
        g_k, c_k = g[keep], c[keep]
        results[name] = {
            "n_grasps": int(len(g_k)),
            "score_median": float(np.median(c_k)) if len(c_k) else 0.0,
            "score_mean": float(np.mean(c_k)) if len(c_k) else 0.0,
            "score_max": float(np.max(c_k)) if len(c_k) else 0.0,
            "topdown_pct": topdown_fraction(g_k) * 100,
        }
    return results


def main():
    ap = argparse.ArgumentParser(description="A/B comparison: CapGrasp vs GraspGen")
    ap.add_argument("--cap", required=True, help="capture dir with instance_clouds.npz + clip_names.json")
    ap.add_argument("--score-thresh", type=float, default=0.5)
    ap.add_argument("--config", default=None)
    ap.add_argument("--scene", default=None)
    ap.add_argument("--skip-run", action="store_true",
                    help="skip running the backends; just compare existing *_out.npz files")
    args = ap.parse_args()
    cap = Path(args.cap).resolve()
    grasp_dir = _HERE.parent / "grasp"

    cfg = load_config(args.config)

    # Get names from clip_names.json (from the identity pipeline)
    clip_path = cap / "clip_names.json"
    if not clip_path.exists():
        print("ERROR: clip_names.json not found — run the identity pipeline first to get CLIP names")
        sys.exit(1)
    names = [o["name"] for o in json.loads(clip_path.read_text())]

    # Check for instance_clouds.npz
    if not (cap / "instance_clouds.npz").exists():
        print("ERROR: instance_clouds.npz not found — run build_instance_clouds_sam.py first")
        sys.exit(1)

    results = {}
    for method in ["capgrasp", "graspgen"]:
        print(f"\n{'='*60}")
        print(f"  A/B TEST: {method.upper()}")
        print(f"{'='*60}")

        out_path = cap / f"{method}_out.npz"
        if args.skip_run and out_path.exists():
            print(f"[skip-run] using existing {out_path}")
        else:
            try:
                out_path = run_grasp_backend(cfg, method, cap, grasp_dir)
            except subprocess.CalledProcessError as e:
                print(f"[WARN] {method} failed: {e.stderr[-500:] if e.stderr else e}")
                results[method] = {}
                continue

        results[method] = analyze_grasps(out_path, names, args.score_thresh)
        print(f"[{method}] analyzed {len(results[method])} objects")

    # ---- Comparison table ----
    all_names = sorted(set(results.get("capgrasp", {}).keys()) |
                       set(results.get("graspgen", {}).keys()))

    print(f"\n{'='*90}")
    print(f"  A/B COMPARISON: CapGrasp vs GraspGen  (score_thresh={args.score_thresh})")
    print(f"{'='*90}")
    print(f"  {'Object':<28s} {'CapGrasp':>8s} {'GraspGen':>8s}  "
          f"{'CG med':>7s} {'GG med':>7s}  {'CG td%':>6s} {'GG td%':>6s}")
    print(f"  {'-'*28} {'-'*8} {'-'*8}  {'-'*7} {'-'*7}  {'-'*6} {'-'*6}")

    for name in all_names:
        cg = results.get("capgrasp", {}).get(name, {})
        gg = results.get("graspgen", {}).get(name, {})
        cg_n = cg.get("n_grasps", 0)
        gg_n = gg.get("n_grasps", 0)
        cg_med = cg.get("score_median", 0)
        gg_med = gg.get("score_median", 0)
        cg_td = cg.get("topdown_pct", 0)
        gg_td = gg.get("topdown_pct", 0)
        print(f"  {name:<28s} {cg_n:>8d} {gg_n:>8d}  "
              f"{cg_med:>7.2f} {gg_med:>7.2f}  {cg_td:>5.0f}% {gg_td:>5.0f}%")

    # Aggregate
    cg_all = [v for v in results.get("capgrasp", {}).values() if v["n_grasps"] > 0]
    gg_all = [v for v in results.get("graspgen", {}).values() if v["n_grasps"] > 0]
    print(f"  {'-'*28} {'-'*8} {'-'*8}  {'-'*7} {'-'*7}  {'-'*6} {'-'*6}")
    cg_total = sum(v["n_grasps"] for v in cg_all)
    gg_total = sum(v["n_grasps"] for v in gg_all)
    cg_avg_med = np.mean([v["score_median"] for v in cg_all]) if cg_all else 0
    gg_avg_med = np.mean([v["score_median"] for v in gg_all]) if gg_all else 0
    cg_avg_td = np.mean([v["topdown_pct"] for v in cg_all]) if cg_all else 0
    gg_avg_td = np.mean([v["topdown_pct"] for v in gg_all]) if gg_all else 0
    print(f"  {'TOTAL':<28s} {cg_total:>8d} {gg_total:>8d}  "
          f"{cg_avg_med:>7.2f} {gg_avg_med:>7.2f}  {cg_avg_td:>5.0f}% {gg_avg_td:>5.0f}%")
    print(f"{'='*90}")

    # Save JSON
    out_json = cap / "ab_grasp_compare.json"
    out_json.write_text(json.dumps({
        "score_thresh": args.score_thresh,
        "capgrasp": results.get("capgrasp", {}),
        "graspgen": results.get("graspgen", {}),
    }, indent=2))
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()

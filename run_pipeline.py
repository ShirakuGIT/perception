"""run_pipeline.py — Standalone CLI for multi-object reconstruction + localization.

Full 4-step pipeline per object:

0. FoundationStereo depth     (foundation_stereo env) -> depth_fs.png
1. SAM3 segmentation          (sam3 env)              -> mask_{slug}.png  (per object)
2+3. SAM3D reconstruction     (sam3d-objects env)     -> {slug}_metric_fp.glb (metric, centered)
4. FoundationPose             (foundationpose env)    -> ob_in_cam/{slug}.txt  T_cam_obj

Usage:
  python run_pipeline.py --rgb /path/to/rgb.png --ir-left ... --cam-K ... --prompts ...

Deployment paths / conda envs / GPU env / logging come from perception.config.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys_path_root = Path(__file__).resolve().parent
sys.path.insert(0, str(sys_path_root))
from perception.config import Config, load_config
from perception.config import conda_run as _conda_run
from perception.config import gpu_env as _gpu_env
from perception.logging import configure_logger, get_logger

log = get_logger(__name__)
STEPS_DIR = sys_path_root / "steps"


def _slug(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("/", "_").replace("-", "_")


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
        tmp = Path(tempfile.mktemp(suffix=f"_{label}.log"))
        tmp.write_text(
            f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
        )
        log.error("[conda:%s] %s FAILED (exit=%d). Full output: %s",
                  env_name_resolved, label, result.returncode, tmp)
        tail = result.stderr[-2048:] if result.stderr else "(no stderr)"
        raise subprocess.CalledProcessError(
            result.returncode, full,
            output=f"Exit {result.returncode}. Last stderr:\n{tail}\n\nFull log: {tmp}",
        )
    return result


def run_pipeline(
    rgb: Path,
    ir_left: Path | None,
    ir_right: Path | None,
    cam_k: Path,
    ir_k: Path | None,
    prompts: list[dict],
    exp_id: str | None = None,
    skip_depth: bool = False,
    skip_seg: bool = False,
    skip_recon: bool = False,
    skip_pose: bool = False,
    cfg: Config | None = None,
    depth_path: Path | None = None,
) -> Path:
    """Run full multi-object pipeline. Returns experiment directory."""
    cfg = cfg or load_config()
    configure_logger(cfg.logging.level, cfg.logging.file)

    exp_id = exp_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp    = Path(cfg.paths.perception_ws) / "experiments" / exp_id
    inp    = exp / "inputs"
    seg    = exp / "segmentation"
    recon_sam3d = exp / "recon_sam3d"
    recon  = exp / "reconstruction"
    aln    = exp / "aligned_meshes"
    obin   = exp / "ob_in_cam"

    for d in [inp, seg, recon / "objects", recon_sam3d, aln, obin]:
        d.mkdir(parents=True, exist_ok=True)

    shutil.copy(rgb, inp / "rgb.png")
    if (inp / "cam_K.json") != cam_k:
        shutil.copy(cam_k, inp / "cam_K.json")
    _ck = json.loads(Path(cam_k).read_text())
    (inp / "cam_K.txt").write_text(
        f"{_ck['fx']}  0.0  {_ck['cx']}\n"
        f"0.0  {_ck['fy']}  {_ck['cy']}\n"
        f"0.0  0.0  1.0\n"
    )

    has_ir = ir_left and ir_right and ir_left.exists() and ir_right.exists()
    if has_ir:
        shutil.copy(ir_left, inp / "ir_left.png")
        shutil.copy(ir_right, inp / "ir_right.png")
        if ir_k:
            shutil.copy(ir_k, inp / "ir_K.txt")

    slugs = []
    for obj in prompts:
        s = obj.get("slug") or _slug(obj["name"])
        obj["slug"] = s
        slugs.append(s)

    (inp / "prompts.json").write_text(json.dumps(prompts, indent=2))

    log.info("=== %s === %d objects: %s", exp_id, len(prompts), [o["name"] for o in prompts])

    # Step 0: FoundationStereo depth
    fs_ckpt = Path(cfg.paths.fs_ckpt)
    fs_cwd  = Path(cfg.paths.foundation_stereo)
    fs_out  = inp / "depth_fs.png"

    if depth_path and depth_path.exists():
        shutil.copy(depth_path, fs_out)
        log.info("STEP 0 — reusing existing depth: %s", depth_path)
    elif skip_depth and fs_out.exists():
        log.info("STEP 0 — skipping (depth_fs.png exists)")
    elif has_ir and fs_ckpt.exists():
        log.info("STEP 0 — FoundationStereo depth ...")
        try:
            _conda(cfg, "foundation_stereo", "python", STEPS_DIR / "stereo_depth.py",
                   "--ir-left",    inp / "ir_left.png",
                   "--ir-right",   inp / "ir_right.png",
                   "--ir-K",       inp / "ir_K.txt",
                   "--cam-K",      inp / "cam_K.json",
                   "--out",        fs_out,
                   "--ckpt-dir",   fs_ckpt,
                   "--valid-iters","32",
                   cwd=fs_cwd)
            if fs_out.exists() and fs_out.stat().st_size > 1000:
                log.info("STEP 0 — FoundationStereo OK (%d KB)", fs_out.stat().st_size // 1024)
            else:
                raise RuntimeError("FS output empty")
        except subprocess.CalledProcessError as e:
            log.error("STEP 0 — FS FAILED: %s", e.output[:500] if hasattr(e, "output") else str(e))
            hw_depth = inp / "depth_hw.png"
            if hw_depth.exists():
                shutil.copy(hw_depth, fs_out)
                log.info("STEP 0 — fell back to hardware depth")
        except Exception as e:
            log.error("STEP 0 — FS FAILED: %s", e)
            hw_depth = inp / "depth_hw.png"
            if hw_depth.exists():
                shutil.copy(hw_depth, fs_out)
    else:
        log.info("STEP 0 — no IR pair or checkpoint, skipping FoundationStereo")
        for cand in [inp / "depth_hw.png", inp / "depth.png"]:
            if cand.exists():
                shutil.copy(cand, fs_out)
                log.info("STEP 0 — using %s as depth", cand.name)
                break

    if not fs_out.exists():
        raise FileNotFoundError(f"No depth image available — cannot continue ({fs_out})")

    shutil.copy(fs_out, inp / "depth.png")

    # Auto-generated colorized depth
    try:
        import imageio.v2 as _iio
        import matplotlib.cm as _cm
        import numpy as _np
        _d = _iio.imread(str(fs_out)).astype(_np.float32)
        _v = _d > 0
        if _v.any():
            _d_n = _np.zeros_like(_d, dtype=_np.uint8)
            _d_n[_v] = ((_d[_v] - _d[_v].min()) / (_d[_v].max() - _d[_v].min()) * 255).astype(_np.uint8)
            _d_c = (_cm.turbo(_d_n / 255.0)[:, :, :3] * 255).astype(_np.uint8)
            _iio.imwrite(str(inp / "depth_fs_colored.png"), _d_c)
    except Exception:
        pass

    # Step 1: SAM3 segmentation
    seg_script = STEPS_DIR / "segment.py"
    if skip_seg and any(seg.glob("mask_*.png")):
        log.info("STEP 1 — skipping (masks exist)")
    else:
        log.info("STEP 1 — SAM3 segmentation ...")
        pr_file = inp / "prompts.json"
        pr_file.write_text(json.dumps([
            [o["name"], o["slug"], o.get("fallbacks", [])] for o in prompts
        ]))
        _conda(cfg, "sam3", "python", seg_script,
               "--rgb",     inp / "rgb.png",
               "--seg-dir", seg,
               "--prompts", pr_file)

    detected_slugs = [p.stem[len("mask_"):] for p in sorted(seg.glob("mask_*.png"))]
    log.info("STEP 1 — detected: %s", detected_slugs)

    if not detected_slugs:
        raise RuntimeError("No objects segmented — check prompts")

    # Step 2+3: SAM3D reconstruction
    sam3d_script = Path(cfg.paths.run_sam3d)
    if skip_recon and any(recon_sam3d.glob("*_metric_fp.glb")):
        log.info("STEP 2+3 — skipping (GLBs exist)")
    else:
        log.info("STEP 2+3 — SAM3D + FoundationStereo reconstruction ...")
        _conda(cfg, "sam3d_objects", "python", sam3d_script,
               "--exp-dir",    exp,
               "--seg-dir",    seg,
               "--out-dir",    recon_sam3d,
               "--depth-file", "depth_fs.png",
               cwd=Path(cfg.paths.sam3d))

    for s in detected_slugs:
        src = recon_sam3d / f"{s}_metric_fp.glb"
        dst = recon / "objects" / f"{s}_true_metric.glb"
        if src.exists():
            shutil.copy(src, dst)
        else:
            log.warning("No GLB for %s — skipping FP", s)

    # Step 4: FoundationPose
    if skip_pose:
        log.info("STEP 4 — skipping")
    else:
        log.info("STEP 4 — FoundationPose localization ...")
        fp_work = exp / "fp_work"
        fp_work.mkdir(exist_ok=True)
        try:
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
        except (subprocess.CalledProcessError, Exception) as e:
            log.error("STEP 4 — FP FAILED: %s", e)

    _print_summary(exp, detected_slugs, recon_sam3d, obin)

    # Save debug visualization artifacts (mask overlay, pose boxes, mesh splat)
    try:
        debug_dir = exp / "debug"
        debug_dir.mkdir(exist_ok=True)
        _save_debug_visualizations(exp, inp, seg, aln, debug_dir)
    except Exception as e:
        log.warning("Debug artifacts skipped: %s", e)

    return exp


def _save_debug_visualizations(exp: Path, inp: Path, seg: Path, aln: Path, out: Path):
    """Save debug visualization images to out/."""
    import imageio.v2 as _iio
    import matplotlib
    import numpy as _np
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt

    rgb_path = inp / "rgb.png"
    if not rgb_path.exists() or not any(aln.glob("*_aligned.glb")):
        return

    rgb = _iio.imread(str(rgb_path))[:, :, :3]
    ck_path = inp / "cam_K.json"
    if not ck_path.exists():
        return
    ck = json.loads(ck_path.read_text())
    fx, fy, cx, cy = ck["fx"], ck["fy"], ck["cx"], ck["cy"]

    # 1. Mask overlay on RGB
    masks = sorted(seg.glob("mask_*.png"))
    if masks:
        fig, ax = _plt.subplots(figsize=(14, 8), dpi=100)
        ax.imshow(rgb)
        palette = _np.array([
            [230,25,75],[60,180,75],[255,225,25],[0,130,200],[245,130,48],
            [145,30,180],[70,240,240],[240,50,230],[210,245,60],[250,190,212],
        ], _np.uint8)
        for i, mp in enumerate(masks):
            mask = _iio.imread(str(mp)) > 128
            overlay = _np.zeros_like(rgb)
            overlay[mask] = palette[i % len(palette)]
            col = palette[i % len(palette)] / 255
            ax.imshow(overlay, alpha=0.35)
            ys, xs = _np.where(mask)
            if len(ys):
                slug = mp.stem.replace("mask_", "")
                ax.text(int(xs.mean()), int(ys.mean()), slug.replace("_", " "),
                        color="white", fontsize=6, weight="bold", ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc=tuple(col), ec="k", alpha=0.8))
        ax.axis("off")
        fig.savefig(str(out / "01_segmentation_overlay.png"), bbox_inches="tight")
        _plt.close(fig)

    # 2. Pose boxes on RGB
    EDGES = [(0,1),(1,3),(3,2),(2,0),(4,5),(5,7),(7,6),(6,4),(0,4),(1,5),(2,6),(3,7)]
    meshes = sorted(aln.glob("*_aligned.glb"))
    if meshes:
        fig, ax = _plt.subplots(figsize=(16, 9), dpi=100)
        ax.imshow(rgb)
        palette = _plt.get_cmap("tab10")
        for i, gp in enumerate(meshes):
            import trimesh
            m = trimesh.load(str(gp), force="mesh")
            if not isinstance(m, trimesh.Trimesh):
                continue
            corners = _np.asarray(m.bounding_box_oriented.vertices)
            z = _np.clip(corners[:, 2], 1e-6, None)
            u = fx * corners[:, 0] / z + cx
            v = fy * corners[:, 1] / z + cy
            col = palette(i % 10)
            for a, b in EDGES:
                ax.plot([u[a], u[b]], [v[a], v[b]], color=col, lw=2.0, alpha=0.9)
        ax.axis("off")
        fig.savefig(str(out / "02_pose_boxes.png"), bbox_inches="tight")
        _plt.close(fig)

    log.info("Debug artifacts saved to %s (%d images)", out,
             len(list(out.glob("*.png"))))


def _print_summary(exp: Path, slugs: list[str], recon_dir: Path, obin: Path):
    try:
        import numpy as np
        import trimesh
    except ImportError:
        log.warning("trimesh not available — skipping mesh summary")
        return

    print(f"\n{'='*72}")
    print(f"  RESULTS  —  exp: {exp.name}")
    print(f"{'='*72}")
    print(f"  {'Object':<30}  {'Mesh bbox (cm)':<26}  {'Max dim':<10}  {'FP pose Z'}")
    print(f"  {'-'*30}  {'-'*26}  {'-'*10}  {'-'*10}")
    for s in slugs:
        bbox_str = "—"
        max_dim_str = "—"
        glb = recon_dir / f"{s}_metric_fp.glb"
        if glb.exists():
            try:
                m = trimesh.load(str(glb), force="mesh")
                if hasattr(m, "vertices") and len(m.vertices) > 0:
                    ext = m.bounding_box.extents * 100
                    bbox_str = f"{ext[0]:.1f} × {ext[1]:.1f} × {ext[2]:.1f}"
                    max_dim_str = f"{max(ext):.1f} cm"
            except Exception:
                pass
        pose_str = "—"
        txt = obin / f"{s}.txt"
        if txt.exists():
            try:
                T = np.loadtxt(str(txt))
                if T.shape == (4, 4):
                    pose_str = f"xyz=({T[0,3]:.3f},{T[1,3]:.3f},{T[2,3]:.3f})m"
            except Exception:
                pass
        print(f"  {s:<30}  {bbox_str:<26}  {max_dim_str:<10}  {pose_str}")
    print(f"{'='*72}")
    print(f"\n  Output dir: {exp}\n")


def main():
    ap = argparse.ArgumentParser(description="Multi-object reconstruction + localization pipeline")
    ap.add_argument("--rgb",       required=True,  help="Path to RGB image")
    ap.add_argument("--ir-left",   default=None,   help="Path to IR left image (for FoundationStereo)")
    ap.add_argument("--ir-right",  default=None,   help="Path to IR right image")
    ap.add_argument("--cam-K",     required=True,  help="Path to cam_K.json (color camera intrinsics)")
    ap.add_argument("--ir-K",      default=None,   help="Path to ir_K.txt (stereo K + baseline)")
    ap.add_argument("--prompts",   default=None,
                    help="JSON string or path to .json file. If omitted, reads scene.yaml.")
    ap.add_argument("--scene",     default=None,   help="Path to scene.yaml (overrides search)")
    ap.add_argument("--config",    default=None,   help="Path to config.yaml (overrides search)")
    ap.add_argument("--exp-id",    default=None,   help="Experiment ID (default: timestamp)")
    ap.add_argument("--skip-depth",  action="store_true", help="Skip FoundationStereo")
    ap.add_argument("--depth",     default=None,   help="Existing depth PNG to reuse (16-bit mm)")
    ap.add_argument("--skip-seg",    action="store_true", help="Skip SAM3 if masks exist")
    ap.add_argument("--skip-recon",  action="store_true", help="Skip SAM3D if GLBs exist")
    ap.add_argument("--skip-pose",   action="store_true", help="Skip FoundationPose")
    ap.add_argument("--vlm", default=None, const="ollama", nargs="?",
                    choices=["ollama", "openai", "hf"],
                    help="Auto-generate prompts via VLM (ollama|openai|hf)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    configure_logger(cfg.logging.level, cfg.logging.file)

    # Parse prompts: VLM > CLI > scene.yaml
    if args.vlm:
        import tempfile as _tf

        from scripts.vlm_generate_prompts import main as vlm_main
        tmp = Path(_tf.mktemp(suffix=".json"))
        try:
            sys.argv = ["vlm_generate_prompts.py", "--rgb", str(args.rgb),
                        "--out", str(tmp), "--backend", args.vlm]
            vlm_main()
            vlm_out = json.loads(tmp.read_text())
            prompts = vlm_out.get("prompts", [])
            known_names = vlm_out.get("known_names", [])
            log.info("VLM detected %d objects: %s", len(prompts), known_names)
        finally:
            tmp.unlink(missing_ok=True)
        if not prompts:
            ap.error("VLM returned no objects — check the image or try --prompts")
    elif args.prompts:
        pval = args.prompts.strip()
        if pval.startswith("[") or pval.startswith("{"):
            prompts = json.loads(pval)
        else:
            prompts = json.loads(Path(pval).read_text())
    else:
        from perception.config import load_scene
        scene = load_scene(args.scene)
        if not scene.prompts:
            ap.error("--prompts is required when scene.yaml has no `prompts:` field")
        prompts = scene.prompts
    if isinstance(prompts, list) and len(prompts) > 0 and isinstance(prompts[0], str):
        prompts = [{"name": p} for p in prompts]

    run_pipeline(
        rgb      = Path(args.rgb),
        ir_left  = Path(args.ir_left)  if args.ir_left  else None,
        ir_right = Path(args.ir_right) if args.ir_right else None,
        cam_k    = Path(args.cam_K),
        ir_k     = Path(args.ir_K)     if args.ir_K     else None,
        prompts  = prompts,
        exp_id   = args.exp_id,
        skip_depth  = args.skip_depth,
        skip_seg    = args.skip_seg,
        skip_recon  = args.skip_recon,
        skip_pose   = args.skip_pose,
        cfg         = cfg,
        depth_path  = Path(args.depth) if args.depth else None,
    )


if __name__ == "__main__":
    main()

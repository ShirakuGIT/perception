"""Laptop helper: run FoundationStereo on a capture's IR pair (on the workstation) -> depth_fs.png.

The FS model + checkpoint live on the workstation (foundation_stereo conda env). This pushes
the capture's ir_left/ir_right/ir_K/cam_K up, runs steps/stereo_depth.py (XFORMERS_DISABLED=1,
PYTHONPATH=FoundationStereo for the `core` package), pulls depth_fs.png back into the capture
dir. Idempotent: skips if depth_fs.png already present (unless force).

Deployment paths (WS host, conda env, FS dir, stereo_depth.py path) come from perception.config.
Returns the local depth_fs.png path. Raw D415 depth (depth_m.npy) is the fallback if IR absent.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from perception.config import Config, load_config


def run_foundation_stereo(cap_dir, force=False, remote_tmp=None, cfg: Config | None = None):
    cap_dir = Path(cap_dir)
    out_local = cap_dir / "depth_fs.png"
    if out_local.exists() and not force:
        return out_local

    cfg = cfg or load_config()
    ws_host = cfg.workstation.host
    ws_fs_dir = cfg.paths.foundation_stereo
    ws_stereo = f"{ws_fs_dir}/stereo_depth.py"
    ws_py = f"~/miniconda3/envs/{cfg.conda_envs.foundation_stereo}/bin/python"
    remote_tmp = remote_tmp or cfg.workstation.remote_tmp

    need = ["ir_left.png", "ir_right.png", "ir_K.txt", "cam_K.json"]
    missing = [f for f in need if not (cap_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"capture missing IR files for FoundationStereo: {missing}")

    subprocess.run(["ssh", ws_host, f"mkdir -p {remote_tmp}"], check=True, timeout=30)
    subprocess.run(
        ["scp", *[str(cap_dir / f) for f in need], f"{ws_host}:{remote_tmp}/"],
        check=True, timeout=120)

    cmd = (
        f"cd {ws_fs_dir} && XFORMERS_DISABLED=1 PYTHONPATH={ws_fs_dir} "
        f"{ws_py} {ws_stereo} "
        f"--ir-left {remote_tmp}/ir_left.png --ir-right {remote_tmp}/ir_right.png "
        f"--ir-K {remote_tmp}/ir_K.txt --cam-K {remote_tmp}/cam_K.json "
        f"--out {remote_tmp}/depth_fs.png"
    )
    print("[FS] running FoundationStereo on workstation ...")
    r = subprocess.run(["ssh", ws_host, cmd], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"FoundationStereo failed:\n{r.stderr[-1500:]}")
    print("[FS]", (r.stdout.strip().splitlines() or [""])[-1])
    subprocess.run(["scp", f"{ws_host}:{remote_tmp}/depth_fs.png", str(out_local)],
                   check=True, timeout=120)
    return out_local


if __name__ == "__main__":
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else None
    if d is None:
        ap = argparse.ArgumentParser()
        ap.add_argument("--cap", required=True, help="capture dir")
        ap.add_argument("--force", action="store_true")
        a = ap.parse_args()
        d = a.cap
        force = a.force
    else:
        force = "--force" in sys.argv
    print("depth_fs ->", run_foundation_stereo(d, force=force))

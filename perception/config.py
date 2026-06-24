"""perception/config.py — installation + scene configuration for the perception pipeline.

A single YAML file (config.yaml) holds deployment-specific values: workstation host, conda +
repo paths, GPU env, tabletop workspace bbox. Env vars override YAML; built-in defaults let
the pipeline run with zero config on the reference workstation. Per-scene object lists
(known names, generic prompts, localization prompts) live in scene.yaml, searched in the
capture dir then cwd.

Both laptop-side orchestrators and the server-side pipeline import this module. If PyYAML is
not installed in the running env, config falls back to env vars + defaults (no YAML), so this
module is safe to import inside any GPU conda env.

Config search order (first found wins):
    1. explicit `path` arg to load_config()
    2. $PERCEPTION_CONFIG env var
    3. ./config.yaml (cwd)
    4. <repo_root>/config.yaml (the directory above this package)

Scene search order (load_scene):
    1. explicit `path` arg
    2. {cap_dir}/scene.yaml (if cap_dir given)
    3. $PERCEPTION_SCENE env var
    4. ./scene.yaml (cwd)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import yaml as _yaml  # optional; falls back to env+defaults if absent
except ImportError:
    _yaml = None

_REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Workstation:
    host: str = "user@workstation"
    remote_tmp: str = "/tmp/perception_pipe"


@dataclass
class Paths:
    perception_ws: str = "~/perception_ws"
    conda: str = "~/miniconda3/bin/conda"
    foundation_stereo: str = ""        # derived from perception_ws if empty
    foundation_pose_repo: str = ""     # derived from perception_ws if empty
    foundation_pose_module: str = ""   # derived from perception_ws if empty
    sam3d: str = ""                    # derived from perception_ws if empty
    run_fp: str = ""                   # derived from perception_ws if empty
    run_sam3d: str = ""                # derived from sam3d if empty
    fs_ckpt: str = ""                  # derived from foundation_stereo if empty
    capgrasp_ckpt: str = ""            # derived from ~ if empty
    graspgen_root: str = ""            # derived from ~ if empty
    graspgen_cfg: str = ""             # derived from ~ if empty
    handeye: str = "~/calibration/handeye_result.json"


@dataclass
class CondaEnvs:
    foundation_stereo: str = "foundation_stereo"
    sam3: str = "sam3"
    sam3d_objects: str = "sam3d-objects"
    foundationpose: str = "foundationpose"
    graspgen: str = "graspgen"


@dataclass
class GPU:
    device: str = "0"
    cuda_home: str = "/usr/local/cuda"
    xformers_disabled: bool = True


@dataclass
class Logging:
    level: str = "INFO"
    file: str = ""


@dataclass
class Config:
    workstation: Workstation = field(default_factory=Workstation)
    paths: Paths = field(default_factory=Paths)
    conda_envs: CondaEnvs = field(default_factory=CondaEnvs)
    gpu: GPU = field(default_factory=GPU)
    logging: Logging = field(default_factory=Logging)
    workspace: tuple = (0.0, -0.60, 0.03, 0.55, 0.25, 0.40)


@dataclass
class Scene:
    known_names: list = field(default_factory=list)
    generic_prompts: list = field(default_factory=lambda: ["box", "can", "bottle"])
    prompts: list = field(default_factory=list)


def _expand(p: str) -> str:
    return os.path.expanduser(os.path.expandvars(p)) if p else p


def _derive_paths(p: Paths) -> Paths:
    p.perception_ws = _expand(p.perception_ws)
    p.conda = _expand(p.conda)
    p.handeye = _expand(p.handeye)
    if not p.foundation_stereo:
        p.foundation_stereo = f"{p.perception_ws}/FoundationStereo"
    if not p.foundation_pose_repo:
        p.foundation_pose_repo = f"{p.perception_ws}/FoundationPose"
    if not p.foundation_pose_module:
        p.foundation_pose_module = f"{p.perception_ws}/SceneComplete/scenecomplete/modules/FoundationPose"
    if not p.sam3d:
        p.sam3d = f"{p.perception_ws}/sam-3d-objects"
    if not p.run_fp:
        p.run_fp = f"{p.perception_ws}/run_foundationpose.py"
    if not p.run_sam3d:
        p.run_sam3d = f"{p.sam3d}/run_sam3d_recon.py"
    if not p.fs_ckpt:
        p.fs_ckpt = f"{p.foundation_stereo}/pretrained_models/23-51-11/model_best_bp2.pth"
    if not p.capgrasp_ckpt:
        p.capgrasp_ckpt = os.path.expanduser("~/CAPGrasp/checkpoints_2d/checkpoints_2d")
    if not p.graspgen_root:
        p.graspgen_root = os.path.expanduser("~/GraspGen")
    if not p.graspgen_cfg:
        p.graspgen_cfg = os.path.expanduser("~/GraspGenModels/checkpoints/graspgen_franka_panda.yml")
    p.foundation_stereo = _expand(p.foundation_stereo)
    p.foundation_pose_repo = _expand(p.foundation_pose_repo)
    p.foundation_pose_module = _expand(p.foundation_pose_module)
    p.sam3d = _expand(p.sam3d)
    p.run_fp = _expand(p.run_fp)
    p.run_sam3d = _expand(p.run_sam3d)
    p.fs_ckpt = _expand(p.fs_ckpt)
    p.capgrasp_ckpt = _expand(p.capgrasp_ckpt)
    p.graspgen_root = _expand(p.graspgen_root)
    p.graspgen_cfg = _expand(p.graspgen_cfg)
    return p


def _apply_env(cfg: Config) -> Config:
    ws = cfg.workstation
    ws.host = os.environ.get("PERCEPTION_WS_HOST", ws.host)
    ws.remote_tmp = os.environ.get("PERCEPTION_WS_TMP", ws.remote_tmp)
    p = cfg.paths
    p.perception_ws = os.environ.get("PERCEPTION_WS_ROOT", p.perception_ws)
    p.conda = os.environ.get("PERCEPTION_CONDA", p.conda)
    p.foundation_stereo = os.environ.get("PERCEPTION_FS_DIR", p.foundation_stereo)
    p.foundation_pose_repo = os.environ.get("PERCEPTION_FP_REPO", p.foundation_pose_repo)
    p.foundation_pose_module = os.environ.get("PERCEPTION_FP_MODULE", p.foundation_pose_module)
    p.sam3d = os.environ.get("PERCEPTION_SAM3D_DIR", p.sam3d)
    p.run_fp = os.environ.get("PERCEPTION_RUN_FP", p.run_fp)
    p.run_sam3d = os.environ.get("PERCEPTION_RUN_SAM3D", p.run_sam3d)
    p.fs_ckpt = os.environ.get("PERCEPTION_FS_CKPT", p.fs_ckpt)
    p.capgrasp_ckpt = os.environ.get("PERCEPTION_CAPGRASP_CKPT", p.capgrasp_ckpt)
    p.graspgen_root = os.environ.get("PERCEPTION_GRASPGEN_ROOT", p.graspgen_root)
    p.graspgen_cfg = os.environ.get("PERCEPTION_GRASPGEN_CFG", p.graspgen_cfg)
    p.handeye = os.environ.get("PERCEPTION_HANDEYE", p.handeye)
    g = cfg.gpu
    g.device = os.environ.get("CUDA_VISIBLE_DEVICES", g.device)
    g.cuda_home = os.environ.get("CUDA_HOME", g.cuda_home)
    if "XFORMERS_DISABLED" in os.environ:
        g.xformers_disabled = os.environ.get("XFORMERS_DISABLED", "").lower() in ("1", "true", "yes")
    ws_env = os.environ.get("PERCEPTION_WORKSPACE")
    if ws_env:
        cfg.workspace = tuple(float(v) for v in ws_env.split(","))
    l = cfg.logging
    l.level = os.environ.get("PERCEPTION_LOG_LEVEL", l.level)
    l.file = os.environ.get("PERCEPTION_LOG_FILE", l.file)
    return cfg


def _find_config(path: Optional[str]) -> Optional[Path]:
    if path:
        return Path(path)
    env_p = os.environ.get("PERCEPTION_CONFIG")
    if env_p:
        return Path(env_p)
    for cand in [Path.cwd() / "config.yaml", _REPO_ROOT / "config.yaml"]:
        if cand.exists():
            return cand
    return None


def load_config(path: Optional[str] = None) -> Config:
    """Load installation config (YAML -> env vars -> defaults). Always returns a Config."""
    cfg = Config()
    fp = _find_config(path)
    if fp is not None and fp.exists() and _yaml is not None:
        data = _yaml.safe_load(fp.read_text()) or {}
        if "workstation" in data:
            for k, v in data["workstation"].items():
                setattr(cfg.workstation, k, v)
        if "paths" in data:
            for k, v in data["paths"].items():
                if hasattr(cfg.paths, k):
                    setattr(cfg.paths, k, v)
        if "conda_envs" in data:
            for k, v in data["conda_envs"].items():
                if hasattr(cfg.conda_envs, k):
                    setattr(cfg.conda_envs, k, v)
        if "gpu" in data:
            for k, v in data["gpu"].items():
                if hasattr(cfg.gpu, k):
                    setattr(cfg.gpu, k, v)
        if "logging" in data:
            for k, v in data["logging"].items():
                if hasattr(cfg.logging, k):
                    setattr(cfg.logging, k, v)
        if "workspace" in data and isinstance(data["workspace"], list):
            cfg.workspace = tuple(float(v) for v in data["workspace"])
    cfg = _apply_env(cfg)
    cfg.paths = _derive_paths(cfg.paths)
    return cfg


def gpu_env(cfg: Config) -> dict:
    """The GPU env-var dict to pass to subprocesses (CUDA_VISIBLE_DEVICES / CUDA_HOME / XFORMERS)."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = cfg.gpu.device
    env["CUDA_HOME"] = cfg.gpu.cuda_home
    if cfg.gpu.xformers_disabled:
        env["XFORMERS_DISABLED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def conda_run(cfg: Config, env_name: str, *cmd, cwd: Optional[str] = None) -> list:
    """Build a `conda run -n <env> ...` command list for subprocess.run."""
    return [cfg.paths.conda, "run", "-n", getattr(cfg.conda_envs, env_name), "--no-capture-output",
            *[str(c) for c in cmd]]


def load_scene(path: Optional[str] = None, cap_dir: Optional[str] = None) -> Scene:
    """Load per-scene object list (known names + generic prompts + localization prompts)."""
    candidates = []
    if path:
        candidates.append(Path(path))
    if cap_dir:
        candidates.append(Path(cap_dir) / "scene.yaml")
    env_p = os.environ.get("PERCEPTION_SCENE")
    if env_p:
        candidates.append(Path(env_p))
    candidates.append(Path.cwd() / "scene.yaml")
    scene = Scene()
    for c in candidates:
        if c.exists() and _yaml is not None:
            data = _yaml.safe_load(c.read_text()) or {}
            scene.known_names = data.get("known_names", scene.known_names)
            scene.generic_prompts = data.get("generic_prompts", scene.generic_prompts)
            scene.prompts = data.get("prompts", scene.prompts)
            return scene
    return scene

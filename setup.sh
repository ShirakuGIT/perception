#!/usr/bin/env bash
# setup.sh — Bootstrap the perception pipeline on a Blackwell GPU workstation.
#
# Two paths:
#   FAST PATH (recommended):  restore from a frozen conda-pack backup.
#     bash envs/restore.sh
#     This unpacks pre-compiled envs (including sm_120 pytorch3d/kaolin/nvdiffrast)
#     in ~10 min — zero compilation. Use this if you have envs/frozen/ specs +
#     env_backups/*.tar.gz from a prior `bash envs/freeze.sh`.
#
#   SLOW PATH (from scratch):  this script.
#     Builds 5 conda envs from requirements files + source compiles.
#     Expected runtime: ~60-90 min (pytorch3d and kaolin compile ~20 min each).
#
# Hardware target: NVIDIA Blackwell (sm_120), CUDA 12.8/13.x driver.
# Tested on: Ubuntu 22.04/24.04, 3× RTX PRO 6000 Blackwell.
#
# Usage:
#   chmod +x setup.sh && ./setup.sh
#
# All steps are idempotent — safe to re-run after partial failures.

set -euo pipefail

# ── Config ──────────────────────────────────────────────────────────────────
# Defaults work on the reference workstation; override via env vars or config.yaml.
CONDA="${CONDA:-$(command -v conda || echo ~/miniconda3/bin/conda)}"
PERCEPTION_WS_ROOT="${PERCEPTION_WS_ROOT:-$(eval echo ~/perception_ws)}"
PIPELINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_ARCH="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0;10.0;12.0}"  # A100..Blackwell

log() { echo -e "\n\033[1;34m[setup] $*\033[0m"; }
die() { echo -e "\033[1;31m[ERROR] $*\033[0m" >&2; exit 1; }
ok()  { echo -e "\033[1;32m  ✓ $*\033[0m"; }

[ -f "$CONDA" ] || die "Conda not found at $CONDA. Install Miniconda first:
  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash Miniconda3-latest-Linux-x86_64.sh -b -p ~/miniconda3"

mkdir -p "$PERCEPTION_WS_ROOT"
cd "$PERCEPTION_WS_ROOT"

TORCH_INDEX="https://download.pytorch.org/whl/cu128"
TORCH_NIGHTLY_INDEX="https://download.pytorch.org/whl/nightly/cu128"

# ══════════════════════════════════════════════════════════════════════════════
# FAST PATH CHECK: if frozen backups exist, suggest restore instead
# ══════════════════════════════════════════════════════════════════════════════
if ls "$PERCEPTION_WS_ROOT"/env_backups/*.tar.gz 2>/dev/null | head -1 > /dev/null; then
    log "Frozen conda-pack backups found in $PERCEPTION_WS_ROOT/env_backups/"
    log "  FAST PATH (recommended):  bash envs/restore.sh    (~10 min, no compilation)"
    log "  SLOW PATH (this script):   continue building from source  (~60-90 min)"
    log ""
    read -p "Use fast path (restore from backup)? [Y/n] " -r
    if [[ ! $REPLY =~ ^[Nn]$ ]]; then
        bash "$PIPELINE_DIR/envs/restore.sh"
        exit $?
    fi
    log "Continuing with slow path (from source) ..."
fi

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Clone external repos
# ══════════════════════════════════════════════════════════════════════════════
log "Section 1: Cloning external repos into $PERCEPTION_WS_ROOT ..."

clone_or_pull() {
    local url=$1 dest=$2 branch=${3:-}
    if [ -d "$dest/.git" ]; then
        ok "$dest already cloned — skipping"
    else
        log "  Cloning $url → $dest"
        if [ -n "$branch" ]; then
            git clone --depth=1 --branch "$branch" "$url" "$dest"
        else
            git clone --depth=1 "$url" "$dest"
        fi
    fi
}

clone_or_pull https://github.com/NVlabs/FoundationStereo.git       "$PERCEPTION_WS_ROOT/FoundationStereo"
clone_or_pull https://github.com/facebookresearch/sam3.git          "$PERCEPTION_WS_ROOT/sam3"
clone_or_pull https://github.com/facebookresearch/sam-3d-objects.git "$PERCEPTION_WS_ROOT/sam-3d-objects"
clone_or_pull https://github.com/NVlabs/FoundationPose.git          "$PERCEPTION_WS_ROOT/FoundationPose"

# pytorch3d needs full history for version detection
if [ ! -d "$PERCEPTION_WS_ROOT/pytorch3d/.git" ]; then
    log "  Cloning pytorch3d (full) ..."
    git clone https://github.com/facebookresearch/pytorch3d.git "$PERCEPTION_WS_ROOT/pytorch3d"
fi

# kaolin needs full history
if [ ! -d "$PERCEPTION_WS_ROOT/kaolin/.git" ]; then
    log "  Cloning kaolin (full) ..."
    git clone https://github.com/NVIDIAGameWorks/kaolin.git "$PERCEPTION_WS_ROOT/kaolin"
    cd "$PERCEPTION_WS_ROOT/kaolin" && git checkout v0.18.0
fi
cd "$PERCEPTION_WS_ROOT"

# Grasp repos (not in perception_ws — live in home)
if [ ! -d "$HOME/CAPGrasp/.git" ]; then
    log "  Cloning CAPGrasp → ~/CAPGrasp (see config.yaml paths.capgrasp_ckpt for checkpoints)"
    log "  WARNING: CAPGrasp is not public — install manually if you have access."
fi
if [ ! -d "$HOME/GraspGen/.git" ]; then
    log "  Cloning GraspGen → ~/GraspGen"
    log "  WARNING: GraspGen is not public — install manually if you have access."
fi

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: Create conda environments
# ══════════════════════════════════════════════════════════════════════════════

# ── ENV: foundation_stereo ────────────────────────────────────────────────────
log "Section 2a: foundation_stereo env (Python 3.11) ..."
$CONDA create -n foundation_stereo python=3.11 -y || true
$CONDA run -n foundation_stereo pip install -r "$PIPELINE_DIR/envs/requirements_foundation_stereo.txt" \
    --extra-index-url "$TORCH_INDEX" --quiet
[ -f "$PERCEPTION_WS_ROOT/FoundationStereo/setup.py" ] && \
    $CONDA run -n foundation_stereo pip install -e "$PERCEPTION_WS_ROOT/FoundationStereo" --quiet
ok "foundation_stereo done"

# ── ENV: sam3 ────────────────────────────────────────────────────────────────
log "Section 2b: sam3 env (Python 3.12) ..."
$CONDA create -n sam3 python=3.12 -y || true
$CONDA run -n sam3 pip install -r "$PIPELINE_DIR/envs/requirements_sam3.txt" \
    --extra-index-url "$TORCH_INDEX" --quiet
$CONDA run -n sam3 pip install -e "$PERCEPTION_WS_ROOT/sam3" --quiet
ok "sam3 done"

# ── ENV: sam3d-objects ───────────────────────────────────────────────────────
log "Section 2c: sam3d-objects env (Python 3.11) ..."
$CONDA create -n sam3d-objects python=3.11 -y || true
# CUDA 12.1 toolkit inside env (needed by spconv-cu121 + gsplat JIT)
$CONDA install -n sam3d-objects -c conda-forge cuda-toolkit=12.1 -y || true
$CONDA run -n sam3d-objects pip install \
    torch==2.7.0+cu128 torchvision==0.22.0+cu128 torchaudio==2.7.0+cu128 \
    --extra-index-url "$TORCH_INDEX" --quiet
$CONDA run -n sam3d-objects pip install spconv-cu121==2.3.8 --quiet
$CONDA run -n sam3d-objects pip install \
    -r "$PIPELINE_DIR/envs/requirements_sam3d_objects.txt" \
    --extra-index-url "$TORCH_INDEX" \
    --ignore-requires-python --quiet || true

# pytorch3d from pre-built wheel (fastest; falls back to source compile)
log "  Installing pytorch3d for sam3d-objects ..."
PT3D_WHEEL="https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py311_cu128_pyt270/pytorch3d-0.7.9-cp311-cp311-linux_x86_64.whl"
$CONDA run -n sam3d-objects pip install "$PT3D_WHEEL" --quiet 2>/dev/null || {
    log "  Pre-built wheel failed — building pytorch3d from source (~20 min) ..."
    cd "$PERCEPTION_WS_ROOT/pytorch3d" && git checkout v0.7.9
    $CONDA run -n sam3d-objects bash -c \
        "FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST='$CUDA_ARCH' pip install -e . --no-build-isolation --quiet"
    cd "$PERCEPTION_WS_ROOT"
}

# kaolin from source
log "  Building kaolin for sam3d-objects (~20 min) ..."
$CONDA run -n sam3d-objects bash -c \
    "cd '$PERCEPTION_WS_ROOT/kaolin' && TORCH_CUDA_ARCH_LIST='$CUDA_ARCH' pip install -e . --no-build-isolation --quiet" || \
    log "  WARNING: kaolin build failed — non-critical for basic pipeline"

# sam3d_objects from source
$CONDA run -n sam3d-objects pip install -e "$PERCEPTION_WS_ROOT/sam-3d-objects" --quiet
ok "sam3d-objects done"

# ── ENV: foundationpose ─────────────────────────────────────────────────────
log "Section 2d: foundationpose env (Python 3.10) ..."
$CONDA create -n foundationpose python=3.10 -y || true
# Nightly torch for FoundationPose warp-lang compatibility
$CONDA run -n foundationpose pip install \
    --pre torch torchvision torchaudio \
    --extra-index-url "$TORCH_NIGHTLY_INDEX" --quiet 2>/dev/null || {
    log "  Nightly unavailable — using stable torch 2.7.0+cu128"
    $CONDA run -n foundationpose pip install \
        torch==2.7.0+cu128 torchvision==0.22.0+cu128 torchaudio==2.7.0+cu128 \
        --extra-index-url "$TORCH_INDEX" --quiet
}
$CONDA run -n foundationpose pip install \
    -r "$PIPELINE_DIR/envs/requirements_foundationpose.txt" \
    --extra-index-url "$TORCH_NIGHTLY_INDEX" --quiet || true

# pytorch3d for foundationpose (Python 3.10 → source build)
log "  Installing pytorch3d for foundationpose ..."
$CONDA run -n foundationpose bash -c \
    "cd '$PERCEPTION_WS_ROOT/pytorch3d' && git checkout v0.7.9 && \
     FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST='$CUDA_ARCH' pip install -e . --no-build-isolation --quiet" || \
    log "  WARNING: pytorch3d build failed for foundationpose"

# SceneComplete / FoundationPose from source
$CONDA run -n foundationpose pip install -e "$PERCEPTION_WS_ROOT/FoundationPose" --quiet || true
ok "foundationpose done"

# ── ENV: graspgen ───────────────────────────────────────────────────────────
log "Section 2e: graspgen env (Python 3.10) ..."
$CONDA create -n graspgen python=3.10 -y || true
$CONDA run -n graspgen pip install -r "$PIPELINE_DIR/envs/requirements_graspgen.txt" \
    --extra-index-url "$TORCH_INDEX" --quiet
# CapGrasp + GraspGen from source (if available)
[ -f "$HOME/CAPGrasp/setup.py" ] && $CONDA run -n graspgen pip install -e "$HOME/CAPGrasp" --quiet || \
    log "  WARNING: CAPGrasp not found at ~/CAPGrasp — grasp generation (capgrasp) will not work"
[ -f "$HOME/GraspGen/setup.py" ] && $CONDA run -n graspgen pip install -e "$HOME/GraspGen" --quiet || \
    log "  WARNING: GraspGen not found at ~/GraspGen — grasp generation (graspgen) will not work"
ok "graspgen done"

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Model checkpoints
# ══════════════════════════════════════════════════════════════════════════════
log "Section 3: Model checkpoints ..."

# FoundationStereo checkpoint (manual download required)
FS_CKPT_DIR="$PERCEPTION_WS_ROOT/FoundationStereo/pretrained_models/23-51-11"
if [ ! -f "$FS_CKPT_DIR/model_best_bp2.pth" ]; then
    mkdir -p "$FS_CKPT_DIR"
    log "  Download FoundationStereo checkpoint from:"
    log "    https://github.com/NVlabs/FoundationStereo/releases"
    log "  Place at: $FS_CKPT_DIR/model_best_bp2.pth"
fi

# SAM3 checkpoints — download via HuggingFace
if [ ! -d "$PERCEPTION_WS_ROOT/sam3/checkpoints" ]; then
    log "  Downloading SAM3 checkpoints from HuggingFace ..."
    $CONDA run -n sam3 python -c "
from huggingface_hub import snapshot_download
snapshot_download('facebook/sam3', local_dir='$PERCEPTION_WS_ROOT/sam3/checkpoints')
" || log "  WARNING: SAM3 checkpoint download failed — try manually"
fi

# SAM3D + MoGe — auto-downloaded on first run (HF hub)
log "  SAM3D-objects + MoGe checkpoints auto-download on first run (HuggingFace)."

# FoundationPose weights — manual
FP_CKPT="$PERCEPTION_WS_ROOT/FoundationPose/weights"
if [ ! -d "$FP_CKPT" ] || [ -z "$(ls -A $FP_CKPT 2>/dev/null)" ]; then
    log "  Download FoundationPose weights from:"
    log "    https://github.com/NVlabs/FoundationPose (GDrive links)"
    log "  Place at: $FP_CKPT/"
fi

# CapGrasp / GraspGen checkpoints — manual
log "  CapGrasp checkpoints: ~/CAPGrasp/checkpoints_2d/ (see config.yaml paths.capgrasp_ckpt)"
log "  GraspGen checkpoints: ~/GraspGenModels/checkpoints/ (see config.yaml paths.graspgen_cfg)"

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: Apply patches and config
# ══════════════════════════════════════════════════════════════════════════════
log "Section 4: Applying pipeline config patches ..."

# Copy fixed pipeline.yaml for sam3d-objects (model_kwargs fix)
PIPELINE_YAML_SRC="$PIPELINE_DIR/sam3d_config/pipeline_hf.yaml"
PIPELINE_YAML_DST="$PERCEPTION_WS_ROOT/sam-3d-objects/checkpoints/hf/pipeline.yaml"
if [ -f "$PIPELINE_YAML_SRC" ]; then
    mkdir -p "$(dirname "$PIPELINE_YAML_DST")"
    cp "$PIPELINE_YAML_SRC" "$PIPELINE_YAML_DST"
    ok "pipeline.yaml → $PIPELINE_YAML_DST"
fi

# Copy pipeline scripts to their deploy locations
cp "$PIPELINE_DIR/run_foundationpose.py" "$PERCEPTION_WS_ROOT/" 2>/dev/null && ok "run_foundationpose.py → $PERCEPTION_WS_ROOT/"
cp "$PIPELINE_DIR/run_sam3d_recon.py" "$PERCEPTION_WS_ROOT/sam-3d-objects/" 2>/dev/null && \
    ok "run_sam3d_recon.py → $PERCEPTION_WS_ROOT/sam-3d-objects/"
cp "$PIPELINE_DIR/steps/stereo_depth.py" "$PERCEPTION_WS_ROOT/FoundationStereo/" 2>/dev/null && \
    ok "stereo_depth.py → $PERCEPTION_WS_ROOT/FoundationStereo/"

# Copy config example
if [ ! -f "$PIPELINE_DIR/config.yaml" ]; then
    cp "$PIPELINE_DIR/config.example.yaml" "$PIPELINE_DIR/config.yaml"
    ok "config.yaml created from example — edit for your workstation"
fi

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Verify
# ══════════════════════════════════════════════════════════════════════════════
log "Section 5: Smoke-testing imports ..."

$CONDA run -n foundation_stereo python -c \
    "import torch, omegaconf, timm, open3d; print(f'foundation_stereo: torch={torch.__version__} cuda={torch.cuda.is_available()}')" || \
    log "  WARNING: foundation_stereo import check failed"

$CONDA run -n sam3 python -c \
    "import torch, transformers; print(f'sam3: torch={torch.__version__} transformers={transformers.__version__}')" || \
    log "  WARNING: sam3 import check failed"

$CONDA run -n sam3d-objects python -c \
    "import torch, gsplat, trimesh; print(f'sam3d-objects: torch={torch.__version__} gsplat={gsplat.__version__}')" || \
    log "  WARNING: sam3d-objects import check failed"

$CONDA run -n foundationpose python -c \
    "import torch, trimesh, open3d; print(f'foundationpose: torch={torch.__version__} cuda={torch.cuda.is_available()}')" || \
    log "  WARNING: foundationpose import check failed"

$CONDA run -n graspgen python -c \
    "import torch, trimesh; print(f'graspgen: torch={torch.__version__} cuda={torch.cuda.is_available()}')" || \
    log "  WARNING: graspgen import check failed"

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: Freeze (optional — create a backup for fast redeploy)
# ══════════════════════════════════════════════════════════════════════════════
log "Section 6: Freeze backup (optional) ..."
log "  To create a binary freeze of these envs for fast redeploy:"
log "    bash envs/freeze.sh"
log "  To restore from a freeze:"
log "    bash envs/restore.sh"
log "  See envs/frozen/ for specs (git-tracked) and ~/perception_ws/env_backups/ for archives."

log "
═══════════════════════════════════════════════════════════════
Setup complete!

Environments created:
  foundation_stereo  — FoundationStereo stereo depth
  sam3               — SAM3 segmentation + CLIP naming
  sam3d-objects      — SAM3D reconstruction
  foundationpose     — FoundationPose 6DoF localization
  graspgen           — CapGrasp + GraspGen grasp generation

Next steps:
  1. Edit config.yaml for your workstation (host, paths, handeye)
  2. Download remaining checkpoints (see Section 3 messages above)
  3. Run:  python run_pipeline.py --rgb ... --cam-K ... --prompts ...
  4. Freeze:  bash envs/freeze.sh   (creates a backup for instant redeploy)
═══════════════════════════════════════════════════════════════
"

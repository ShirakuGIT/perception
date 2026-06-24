#!/usr/bin/env bash
# restore.sh — One-shot restore of all conda environments from frozen backup.
#
# Reverses freeze.sh:
#   1. Unpacks conda-pack archives → conda envs (no compilation needed)
#   2. Re-clones source repos at the pinned git commits
#   3. Applies saved dirty diffs (local modifications that weren't committed)
#   4. Copies pipeline scripts + config patches to the right locations
#
# Prerequisites:
#   - conda installed at ~/miniconda3 (or CONDA env var set)
#   - env_backups/ directory with <env>.tar.gz archives (from freeze.sh)
#   - envs/frozen/ specs in this repo (git-tracked)
#   - Checkpoints: must be restored manually (see envs/frozen/checkpoints.json)
#     FS checkpoint (~3.3GB) and FP weights are too large for git — restore from
#     your separate checkpoint backup or re-download from the upstream release pages.
#
# Usage:
#   bash envs/restore.sh                    # restore all envs + repos
#   bash envs/restore.sh --envs-only        # skip repo re-clone (envs already unpacked)
#   bash envs/restore.sh --repos-only       # skip env unpack
#   CONDA=/path/to/conda BACKUP_DIR=/path/to/backups bash envs/restore.sh
#
# Expected runtime: ~10 min (unpacking tar.gz is much faster than compiling pytorch3d).

set -euo pipefail

CONDA="${CONDA:-$(command -v conda || echo ~/miniconda3/bin/conda)}"
PERCEPTION_WS_ROOT="${PERCEPTION_WS_ROOT:-$(eval echo ~/perception_ws)}"
BACKUP_DIR="${BACKUP_DIR:-$PERCEPTION_WS_ROOT/env_backups}"
ENVS="foundation_stereo sam3 sam3d-objects foundationpose graspgen"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FROZEN_DIR="$REPO_DIR/envs/frozen"

MODE="all"
case "${1:-}" in
    --envs-only)  MODE="envs" ;;
    --repos-only) MODE="repos" ;;
    --help|-h)    echo "Usage: bash envs/restore.sh [--envs-only|--repos-only]"; exit 0 ;;
esac

log() { echo -e "\n\033[1;34m[restore] $*\033[0m"; }
die() { echo -e "\033[1;31m[ERROR] $*\033[0m" >&2; exit 1; }

[ -f "$CONDA" ] || die "conda not found at $CONDA. Set CONDA= env var or install Miniconda."
CONDA_BASE="$($CONDA info --base)"
mkdir -p "$PERCEPTION_WS_ROOT"

# ── Step 1: Unpack conda envs ──────────────────────────────────────────────
if [ "$MODE" = "all" ] || [ "$MODE" = "envs" ]; then
    log "Step 1: Unpacking conda envs from $BACKUP_DIR ..."

    for env in $ENVS; do
        ARCHIVE="$BACKUP_DIR/${env}.tar.gz"
        ENV_DIR="$CONDA_BASE/envs/$env"

        if [ -d "$ENV_DIR" ] && [ -f "$ENV_DIR/bin/python" ]; then
            log "  $env already exists — skipping (rm -rf $ENV_DIR to force)"
            continue
        fi

        if [ ! -f "$ARCHIVE" ]; then
            log "  WARNING: $ARCHIVE not found — $env will NOT be restored"
            log "    If you have the archive elsewhere, set BACKUP_DIR=<dir>"
            continue
        fi

        log "  Unpacking $env ..."
        mkdir -p "$ENV_DIR"
        tar -xzf "$ARCHIVE" -C "$ENV_DIR"

        # conda-unpack repairs hardcoded paths (PREFIX placeholders in scripts)
        if [ -f "$ENV_DIR/bin/conda-unpack" ]; then
            "$ENV_DIR/bin/conda-unpack" 2>/dev/null || \
                log "    conda-unpack had warnings (usually harmless for pip-only envs)"
        fi

        # Verify
        if [ -f "$ENV_DIR/bin/python" ]; then
            PYVER=$("$ENV_DIR/bin/python" --version 2>&1)
            log "  ✓ $env restored ($PYVER)"
        else
            die "  $env unpack failed — no bin/python found"
        fi
    done
fi

# ── Step 2: Re-clone source repos at pinned commits ───────────────────────
if [ "$MODE" = "all" ] || [ "$MODE" = "repos" ]; then
    log "Step 2: Re-cloning source repos at pinned commits ..."

    REPOS_JSON="$FROZEN_DIR/source_repos.json"
    if [ ! -f "$REPOS_JSON" ]; then
        log "  WARNING: source_repos.json not found — skipping repo restore"
    else
        python3 -c "
import json, subprocess, os, sys
from pathlib import Path
perception_ws = os.environ.get('PERCEPTION_WS_ROOT', os.path.expanduser('~/perception_ws'))
repos = json.loads(Path('$REPOS_JSON').read_text())
for name, info in repos.items():
    if info.get('status') == 'MISSING':
        print(f'  {name}: MISSING (was not present at freeze time)')
        continue
    path = info['path']
    remote = info.get('remote', '')
    commit = info['commit']
    if not remote:
        print(f'  {name}: no remote URL — skipping')
        continue
    if os.path.isdir(f'{path}/.git'):
        print(f'  {name}: already exists at {path} — skipping')
        continue
    print(f'  {name}: cloning {remote} → {path} @ {commit[:8]}')
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    r = subprocess.run(['git', 'clone', remote, path], capture_output=True, text=True)
    if r.returncode != 0:
        print(f'  {name}: CLONE FAILED: {r.stderr[:200]}')
        continue
    # Checkout the pinned commit
    r = subprocess.run(['git', '-C', path, 'checkout', commit],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f'  {name}: CHECKOUT FAILED: {r.stderr[:200]}')
    else:
        print(f'  {name}: ✓ at {commit[:8]}')
" 2>&1
    fi

    # Apply dirty diffs (uncommitted local modifications)
    log "  Applying uncommitted diffs..."
    for repo in FoundationStereo sam3 sam-3d-objects FoundationPose pytorch3d kaolin; do
        PATCH="$FROZEN_DIR/${repo}.patch"
        DEST="$PERCEPTION_WS_ROOT/$repo"
        if [ -f "$PATCH" ] && [ -d "$DEST/.git" ]; then
            log "    $repo: applying patch..."
            (cd "$DEST" && git apply "$PATCH" 2>/dev/null) || \
                log "    $repo: patch apply failed (may already be applied)"
        fi
    done
    for repo in CAPGrasp GraspGen; do
        PATCH="$FROZEN_DIR/${repo}.patch"
        DEST="$HOME/$repo"
        if [ -f "$PATCH" ] && [ -d "$DEST/.git" ]; then
            log "    $repo: applying patch..."
            (cd "$DEST" && git apply "$PATCH" 2>/dev/null) || \
                log "    $repo: patch apply failed (may already be applied)"
        fi
    done
fi

# ── Step 3: Apply pipeline config patches ──────────────────────────────────
log "Step 3: Applying pipeline config patches..."

# Copy fixed pipeline.yaml for sam3d-objects
YAML_SRC="$REPO_DIR/sam3d_config/pipeline_hf.yaml"
YAML_DST="$PERCEPTION_WS_ROOT/sam-3d-objects/checkpoints/hf/pipeline.yaml"
if [ -f "$YAML_SRC" ]; then
    mkdir -p "$(dirname "$YAML_DST")"
    cp "$YAML_SRC" "$YAML_DST"
    log "  ✓ pipeline.yaml → $YAML_DST"
fi

# Copy pipeline scripts to their deploy locations
cp "$REPO_DIR/run_foundationpose.py" "$PERCEPTION_WS_ROOT/" 2>/dev/null && log "  ✓ run_foundationpose.py → $PERCEPTION_WS_ROOT/"
cp "$REPO_DIR/run_sam3d_recon.py" "$PERCEPTION_WS_ROOT/sam-3d-objects/" 2>/dev/null && \
    log "  ✓ run_sam3d_recon.py → $PERCEPTION_WS_ROOT/sam-3d-objects/"
cp "$REPO_DIR/steps/stereo_depth.py" "$PERCEPTION_WS_ROOT/FoundationStereo/" 2>/dev/null && \
    log "  ✓ stereo_depth.py → $PERCEPTION_WS_ROOT/FoundationStereo/"

# ── Step 4: Verify ─────────────────────────────────────────────────────────
log "Step 4: Verifying envs..."

for env in $ENVS; do
    PY="$CONDA_BASE/envs/$env/bin/python"
    if [ ! -f "$PY" ]; then
        log "  ✗ $env: NOT RESTORED"
        continue
    fi
    TORCH_CK=$("$PY" -c "import torch; print(torch.__version__, torch.cuda.is_available())" 2>/dev/null || echo "IMPORT FAILED")
    log "  $env: torch=$TORCH_CK"
done

# Check checkpoint status
log ""
log "Checkpoint status (see envs/frozen/checkpoints.json for paths):"
CKPT_JSON="$FROZEN_DIR/checkpoints.json"
if [ -f "$CKPT_JSON" ]; then
    python3 -c "
import json, os
from pathlib import Path
ckpts = json.loads(Path('$CKPT_JSON').read_text())
for name, info in ckpts.items():
    p = Path(info['path']) if not info['path'].startswith('HF:') else None
    if p:
        status = '✓' if p.exists() else '✗ MISSING — restore manually'
    else:
        cache = Path(info.get('cache', ''))
        status = '✓ (HF cache)' if cache.exists() else '✗ will auto-download on first run'
    print(f'  {name}: {status}')
" 2>&1
fi

log ""
log "═══════════════════════════════════════════════════════════════"
log "Restore complete!"
log ""
log "Manual steps if checkpoints are missing:"
log "  1. FoundationStereo ckpt (~3.3GB):"
log "     Download from https://github.com/NVlabs/FoundationStereo/releases"
log "     → \$PERCEPTION_WS_ROOT/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth"
log "  2. FoundationPose weights:"
log "     Download from https://github.com/NVlabs/FoundationPose (GDrive links)"
log "     → \$PERCEPTION_WS_ROOT/FoundationPose/weights/"
log "  3. SAM3, MoGe: auto-download from HuggingFace on first run"
log "  4. CapGrasp/GraspGen ckpts: restore from your checkpoint backup"
log "═══════════════════════════════════════════════════════════════"

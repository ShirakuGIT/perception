#!/usr/bin/env bash
# freeze.sh — Freeze the current conda environments for one-shot redeploy.
#
# Creates a complete backup of the 5 pipeline conda envs:
#   Tier 1 (text specs, ~KB):   pip freeze, conda export, git commits + dirty diffs,
#                               checkpoint inventory → envs/frozen/ (for git)
#   Tier 2 (binary freeze, ~40GB): conda-pack tar.gz per env → ~/perception_ws/env_backups/
#
# The text specs are ALSO copied to this repo's envs/frozen/ directory for git commit.
# The binary archives stay on the workstation (too large for git).
#
# Usage:
#   ssh workstation 'cd ~/perception_ws/pipeline_server && bash envs/freeze.sh'
#   Or locally if on the workstation:
#   bash envs/freeze.sh
#
# Idempotent: safe to re-run. Overwrites previous backup.
# Expected runtime: ~10-15 min (conda-pack compresses 65GB → ~40GB).

set -euo pipefail

CONDA="${CONDA:-$(command -v conda || echo ~/miniconda3/bin/conda)}"
PERCEPTION_WS_ROOT="${PERCEPTION_WS_ROOT:-$(eval echo ~/perception_ws)}"
BACKUP_DIR="${BACKUP_DIR:-$PERCEPTION_WS_ROOT/env_backups}"
ENVS="foundation_stereo sam3 sam3d-objects foundationpose graspgen"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FROZEN_DIR="$REPO_DIR/envs/frozen"

log() { echo -e "\n\033[1;34m[freeze] $*\033[0m"; }
die() { echo -e "\033[1;31m[ERROR] $*\033[0m" >&2; exit 1; }

[ -f "$CONDA" ] || die "conda not found at $CONDA"
mkdir -p "$BACKUP_DIR" "$FROZEN_DIR"

log "Freezing 5 conda envs → $BACKUP_DIR + specs → $FROZEN_DIR"

# ── Tier 1: Text specs ─────────────────────────────────────────────────────
log "Tier 1: Capturing text specs (pip freeze, conda export, git commits)..."

for env in $ENVS; do
    PY="$($CONDA info --base)/envs/$env/bin/python"
    if [ ! -f "$PY" ]; then
        log "  WARNING: env '$env' not found — skipping"
        echo "MISSING" > "$FROZEN_DIR/${env}_missing"
        continue
    fi
    log "  Capturing specs for $env ..."

    # pip freeze (exact versions)
    "$CONDA" run -n "$env" pip freeze > "$FROZEN_DIR/${env}_pip_freeze.txt" 2>/dev/null

    # conda env export (includes conda-installed packages)
    "$CONDA" env export -n "$env" --no-builds > "$FROZEN_DIR/${env}_conda.yml" 2>/dev/null

    # Key package versions (for quick human inspection)
    "$PY" -c "
import importlib
mods = ['torch','torchvision','gsplat','spconv','pytorch3d','kaolin','nvdiffrast',
        'warp','timm','transformers','trimesh','open3d','scipy','numpy','cv2',
        'imageio','PIL','xformers','flash_attn_3','moge','utils3d']
for m in mods:
    try:
        mod = importlib.import_module(m)
        v = getattr(mod, '__version__', '?')
        print(f'{m}={v}')
    except ImportError: pass
    except Exception as e: print(f'{m}=ERROR:{e}')
import torch
print(f'torch_cuda={torch.version.cuda}')
print(f'cuda_available={torch.cuda.is_available()}')
print(f'arch_list={torch.cuda.get_arch_list()}')
" > "$FROZEN_DIR/${env}_versions.txt" 2>/dev/null
done

# Source repo git commits + dirty diffs
log "  Capturing source repo git state..."
python3 -c "
import json, subprocess, os
from pathlib import Path
perception_ws = os.environ.get('PERCEPTION_WS_ROOT', os.path.expanduser('~/perception_ws'))
repos = {
    'FoundationStereo': f'{perception_ws}/FoundationStereo',
    'sam3': f'{perception_ws}/sam3',
    'sam-3d-objects': f'{perception_ws}/sam-3d-objects',
    'FoundationPose': f'{perception_ws}/FoundationPose',
    'pytorch3d': f'{perception_ws}/pytorch3d',
    'kaolin': f'{perception_ws}/kaolin',
    'CAPGrasp': os.path.expanduser('~/CAPGrasp'),
    'GraspGen': os.path.expanduser('~/GraspGen'),
}
out = {}
for name, path in repos.items():
    r = {'path': path}
    if not os.path.isdir(f'{path}/.git'):
        r['status'] = 'MISSING'
        out[name] = r
        continue
    def git(*args):
        return subprocess.run(['git', '-C', path] + list(args),
                              capture_output=True, text=True).stdout.strip()
    r['commit'] = git('rev-parse', 'HEAD')
    r['short'] = git('rev-parse', '--short', 'HEAD')
    r['branch'] = git('branch', '--show-current')
    r['tag'] = git('describe', '--tags') or 'none'
    r['remote'] = git('config', '--get', 'remote.origin.url')
    dirty = git('status', '--porcelain')
    r['dirty_files'] = dirty.count('\n') + 1 if dirty else 0
    r['dirty_diff'] = dirty
    out[name] = r
Path(os.environ.get('FROZEN_DIR', '.')).joinpath('source_repos.json').write_text(
    json.dumps(out, indent=2))
print(f'  Captured {len(out)} repos')
" 2>&1

# Save dirty diffs as patch files
log "  Saving uncommitted diffs as patch files..."
for repo in FoundationStereo sam3 sam-3d-objects FoundationPose pytorch3d kaolin; do
    d="$PERCEPTION_WS_ROOT/$repo"
    [ -d "$d/.git" ] || continue
    diff=$(cd "$d" && git diff 2>/dev/null)
    if [ -n "$diff" ]; then
        echo "$diff" > "$FROZEN_DIR/${repo}.patch"
        log "    $repo: $(echo "$diff" | wc -l) lines of diff"
    fi
done
for repo in CAPGrasp GraspGen; do
    d="$HOME/$repo"
    [ -d "$d/.git" ] || continue
    diff=$(cd "$d" && git diff 2>/dev/null)
    if [ -n "$diff" ]; then
        echo "$diff" > "$FROZEN_DIR/${repo}.patch"
        log "    $repo: $(echo "$diff" | wc -l) lines of diff"
    fi
done

# Checkpoint inventory
log "  Capturing checkpoint inventory..."
python3 -c "
import json, os
from pathlib import Path
perception_ws = os.environ.get('PERCEPTION_WS_ROOT', os.path.expanduser('~/perception_ws'))
ckpts = {}
# FoundationStereo
p = Path(f'{perception_ws}/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth')
ckpts['foundation_stereo'] = {'path': str(p), 'exists': p.exists(),
    'size_mb': round(p.stat().st_size/1e6, 1) if p.exists() else 0}
# FoundationPose
fp_dir = Path(f'{perception_ws}/FoundationPose/weights')
if fp_dir.exists():
    ckpts['foundation_pose'] = {'path': str(fp_dir), 'exists': True,
        'files': [str(f.relative_to(fp_dir)) for f in fp_dir.rglob('*.pth')[:5]]}
else:
    ckpts['foundation_pose'] = {'path': str(fp_dir), 'exists': False}
# SAM3 (HF cache)
ckpts['sam3'] = {'path': 'HF: facebook/sam3', 'cache': str(Path.home()/'.cache/huggingface')}
# MoGe
moge = Path.home()/'.cache/huggingface/hub/models--ruicheng--moge-vitl'
ckpts['moge'] = {'path': 'HF: ruicheng/moge-vitl', 'exists': moge.exists()}
# CapGrasp
cg = Path.home()/'CAPGrasp/checkpoints_2d/checkpoints_2d'
ckpts['capgrasp'] = {'path': str(cg), 'exists': cg.exists(),
    'dirs': [d.name for d in cg.iterdir() if d.is_dir()][:5] if cg.exists() else []}
# GraspGen
gg = Path.home()/'GraspGenModels/checkpoints'
ckpts['graspgen'] = {'path': str(gg), 'exists': gg.exists(),
    'files': [f.name for f in gg.glob('*.yml')] if gg.exists() else []}
Path(os.environ.get('FROZEN_DIR', '.')).joinpath('checkpoints.json').write_text(
    json.dumps(ckpts, indent=2))
print(f'  Captured {len(ckpts)} checkpoint entries')
" 2>&1

# System info
log "  Capturing system info..."
{
    echo "date: $(date -Iseconds)"
    echo "hostname: $(hostname)"
    echo "uname: $(uname -a)"
    echo "nvidia_driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
    echo "gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
    echo "cuda_dirs: $(ls -d /usr/local/cuda* 2>/dev/null | tr '\n' ' ')"
    echo "conda: $($CONDA --version)"
    echo "python_base: $($CONDA info --base)/bin/python --version 2>&1"
} > "$FROZEN_DIR/system_info.txt"

log "Tier 1 complete: specs in $FROZEN_DIR/"

# ── Tier 2: Binary freeze (conda-pack) ─────────────────────────────────────
log "Tier 2: Binary freeze via conda-pack (this takes ~10-15 min)..."

for env in $ENVS; do
    PY="$($CONDA info --base)/envs/$env/bin/python"
    if [ ! -f "$PY" ]; then
        log "  SKIP $env (not found)"
        continue
    fi
    OUT="$BACKUP_DIR/${env}.tar.gz"
    log "  Packing $env → $OUT ..."
    # --ignore-missing-files: some envs have broken symlinks (pytorch3d build artifacts)
    # --force: overwrite if exists
    "$CONDA" run -n base conda-pack -n "$env" -o "$OUT" --force --ignore-missing-files 2>&1 | \
        grep -v "^$" | tail -3 || {
        log "  WARNING: conda-pack failed for $env — trying without --ignore-missing-files"
        "$CONDA" run -n base conda-pack -n "$env" -o "$OUT" --force 2>&1 | tail -3 || \
            die "conda-pack failed for $env"
    }
    SZ=$(du -sh "$OUT" | cut -f1)
    log "  ✓ $env → $OUT ($SZ)"
done

# Manifest
log "  Writing manifest..."
{
    echo "Frozen: $(date -Iseconds)"
    echo "Host: $(hostname)"
    echo ""
    echo "Archives:"
    for env in $ENVS; do
        OUT="$BACKUP_DIR/${env}.tar.gz"
        if [ -f "$OUT" ]; then
            SZ=$(du -sh "$OUT" | cut -f1)
            echo "  $env.tar.gz  $SZ"
        fi
    done
    echo ""
    echo "Total: $(du -shc $BACKUP_DIR/*.tar.gz 2>/dev/null | tail -1 | cut -f1)"
    echo ""
    echo "Specs: envs/frozen/ in the pipeline repo"
    echo "Restore: bash envs/restore.sh"
} > "$BACKUP_DIR/MANIFEST.txt"

log "Done! Archives in $BACKUP_DIR/, specs in $FROZEN_DIR/"
log "Commit the specs:  cd $REPO_DIR && git add envs/frozen/ && git commit -m 'freeze: conda env specs + source repo state'"

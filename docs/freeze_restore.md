# Environment Freeze & Restore

Managing 5 conda environments with source-built packages (pytorch3d, kaolin, nvdiffrast) is
the most fragile part of the pipeline. The `freeze.sh` and `restore.sh` scripts solve this by
creating binary backups of the exact working state.

## Freezing

```bash
# On the workstation, from the pipeline repo:
bash envs/freeze.sh
```

This creates:

**Tier 1 — Text specs** (git-tracked, `envs/frozen/`):
- `pip freeze` output for each env (exact package versions)
- `conda env export` for each env
- Key package versions + torch CUDA arch list
- Git commits and uncommitted diffs of source repos
- Checkpoint inventory
- System info (driver, GPU, CUDA directories)

**Tier 2 — Binary archives** (on workstation, `~/perception_ws/env_backups/`):
- `foundation_stereo.tar.gz` — 4.8 GB
- `sam3.tar.gz` — 4.8 GB
- `sam3d-objects.tar.gz` — 9.8 GB
- `foundationpose.tar.gz` — 7.9 GB
- `graspgen.tar.gz` — 4.6 GB
- **Total: ~32 GB**

The binary archives include compiled `.so` files for pytorch3d, kaolin, and nvdiffrast with
sm_120 CUDA kernels — no recompilation needed on restore.

## Restoring

```bash
# Restore ALL environments from binary archives:
bash envs/restore.sh

# Restore only environments or only repos:
bash envs/restore.sh --envs-only
bash envs/restore.sh --repos-only
```

The restore script:
1. Unpacks each `.tar.gz` into the correct conda env directory
2. Runs `conda-unpack` to fix hardcoded paths
3. Re-clones source repos at the saved git commits
4. Applies saved uncommitted diffs (local modifications)
5. Copies pipeline scripts to deploy locations
6. Verifies each env by importing `torch`

Expected runtime: ~10 minutes (versus 60-90 minutes for a source build).

## Important Notes

- The binary archives are **too large for git** — they stay on the workstation's local disk
  (`~/perception_ws/env_backups/`). The text specs in `envs/frozen/` are git-tracked and sufficient
  to rebuild from source if needed.
- The `foundationpose` env uses a **specific nightly torch** (`2.12.0.dev...`) that gets
  pruned from PyPI. The binary freeze is the only reliable way to reproduce it.
- After updating an environment (adding packages, upgrading), re-run `freeze.sh` and commit
  the updated text specs.

## Backup Strategy Recommendations

| Location | What | Cost | Recovery Time |
|---|---|---|---|
| Workstation disk (2.1 TB free) | Binary archives (~32 GB) | Free | ~10 min |
| Git repo | Text specs (~500 KB) | Free | ~40 min (recompile) |
| Cloud (Backblaze B2, optional) | rsync of archives | ~$0.16/month | ~10 min (after download) |

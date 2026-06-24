# Contributing

Thanks for your interest in the perception pipeline! This is an evolving research repo —
contributions are welcome.

## Getting Started

1. **Fork** the repo and clone your fork.
2. **Install**: follow [`docs/INSTALL.md`](docs/INSTALL.md). The fast path (`envs/restore.sh`)
   takes ~10 min if frozen backups exist; the slow path (`setup.sh`) takes ~60-90 min.
3. **Configure**: `cp config.example.yaml config.yaml` and edit for your workstation.
4. **Verify**: `python -m pytest tests/` (33 unit tests, no GPU needed).

## How to Contribute

### Reporting Bugs

Open an issue using the **Bug Report** template. Include:
- What you expected vs what happened
- The exact command you ran
- The env name (`foundation_stereo`, `sam3`, `sam3d-objects`, `foundationpose`, `graspgen`)
- Relevant log output (the pipeline prints `[pipeline]` / `[conda:env]` prefixes)
- GPU model + CUDA driver version (`nvidia-smi`)

### Requesting Features

Open an issue using the **Feature Request** template. Describe the use case, not just the
solution — research pipelines have many valid approaches.

### Pull Requests

1. Create a branch: `git checkout -b feat/your-feature` or `fix/your-bugfix`.
2. Make changes. Follow the existing code style:
   - Keep functions short and composable.
   - Config values go in `config.yaml` / `scene.yaml`, not hardcoded.
3. If adding a new pipeline stage or config field, update:
   - `perception/config.py` (add the field + env-var override)
   - `config.example.yaml` (document it)
4. Run `python -m pytest tests/` — all tests must pass.
5. Run `vulture perception/ pipeline.py run_pipeline.py run_foundationpose.py run_sam3d_recon.py steps/ grasp/ scripts/ --min-confidence 60` — no dead code.
6. Open a PR with a clear description of what changed and why.

### Commit Style

Short imperative commits, conventional prefixes:
```
feat: add --grasp-method graspgen to unified runner
fix: apply oriented_bounds to_origin before FP est.register()
docs: generalize INSTALL.md for non-lab deployments
refactor: extract capture_io.py from m2t2_client
```

## Architecture Context

The single-identity invariant (segment once → name once → propagate mask id) is the core design
principle. Breaking it reintroduces the grasp↔object misbinding bug. See `docs/SERVERS.md` for
the SSH-exec pattern documentation.

## Environment Management

- **Frozen specs** live in `envs/frozen/` (pip freeze, conda export, git commits, dirty diffs).
  These are the ground truth for reproducing a working setup.
- **`envs/freeze.sh`** captures the current state; **`envs/restore.sh`** restores it.
- If you change an env (install a new package, upgrade a dep), re-run `freeze.sh` and commit
  the updated specs in `envs/frozen/`.
- The `foundationpose` env uses a specific nightly torch that gets pruned from PyPI — the
  conda-pack binary freeze is the only reliable way to reproduce it. Always keep a frozen backup.

## License

MIT — see [`LICENSE`](LICENSE). By contributing, you agree your contributions are licensed
under the same terms.

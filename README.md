# Perception Pipeline

A real-time **perception + grasp generation** pipeline for robot manipulation research. Runs
GPU-heavy models (FoundationStereo, SAM3, SAM3D, FoundationPose, CapGrasp, GraspGen) on a
workstation, orchestrated from a laptop via SSH.

**Core principle:** segment ONCE (SAM3), name ONCE (CLIP + Hungarian), propagate that single
mask id to both localization and grasp branches. Grasps come 100% from the real
FoundationStereo cloud — never the reconstructed mesh.

```mermaid
flowchart TD
    A(["Camera Capture<br/>rgb.png + ir_left/right + cam_K"]) --> B["FoundationStereo<br/>Dense metric depth"]
    B --> C["SAM3 Segmentation<br/>Generic prompts → instance masks"]
    C --> D["CLIP + Hungarian<br/>Closed-set naming → {id: name}"]
    D --> E{"mask_{slug}.png<br/>Shared identity key"}
    
    E -- Localization --> F["SAM3D Reconstruction<br/>Per-mask metric mesh"]
    F --> G["FoundationPose<br/>Mesh + mask → 6DoF pose"]
    G --> H["ob_in_cam/{slug}.txt<br/>aligned_meshes/{slug}.glb"]
    
    E -- Grasp --> I["Crop REAL cloud<br/>Per-mask depth backprojection"]
    I --> J{"--grasp-method"}
    J -- "capgrasp (default)" --> K["CapGrasp<br/>Top-down cone + 20-step refine"]
    J -- "graspgen" --> L["GraspGen<br/>Unconstrained 6-DOF"]
    K --> M["grasps_ext.npz<br/>{name→poses, conf}"]
    L --> M
```

## Table of Contents

- [Quick Start](#quick-start)
- [Multiple Choice Options](#multiple-choice-options)
- [Results](#results)
- [Pipeline](#pipeline)
- [File Layout](#file-layout)
- [Configuration](#configuration)
- [Environment Management](#environment-management)
- [Documentation](#documentation)
- [Testing](#testing)
- [License](#license)

## Quick Start

```bash
# 1. Install
pip install -e .                              # laptop deps
# On workstation: bash setup.sh                # ~60 min (or bash envs/restore.sh for ~10 min)

# 2. Configure
cp config.example.yaml config.yaml            # edit workstation.host, paths.perception_ws, paths.handeye

# 3. Run perception pipeline (localization)
python run_pipeline.py --rgb inputs/rgb.png --ir-left inputs/ir_left.png \
  --ir-right inputs/ir_right.png --cam-K inputs/cam_K.json \
  --prompts '[{"name":"black spray can","fallbacks":["spray can"]}]'

# 4. Run grasp identity pipeline
python grasp/run_identity_pipeline.py --cap captures/my_scene --render --grasp-method capgrasp

# 5. Run unified (localization + grasps)
python grasp/run_unified.py --cap captures/my_scene --localize-mode known-mesh
```

Full setup: [`docs/INSTALL.md`](docs/INSTALL.md). Config reference: [`docs/configuration.md`](docs/configuration.md). GPU execution: [`docs/SERVERS.md`](docs/SERVERS.md).

## Multiple Choice Options

| Option | Values | Default |
|---|---|---|
| Grasp backend (`--grasp-method`) | `capgrasp` (top-down, 99% vertical) or `graspgen` (side grasps) | `capgrasp` |
| Localization mode (`--localize-mode`) | `known-mesh` (cached CAD), `reconstruct` (SAM3D), `none` (grasps only) | `known-mesh` |
| VLM auto-prompter (`--vlm`) | `ollama`, `openai`, `hf` (auto-generate prompts from RGB) | off |

## Results

| | |
|---|---|
| SAM3 seg + naming (9/9) · CapGrasp grasps | Per-object grasps (real cloud) · Best per object |
| ![](docs/assets/01_segmentation_naming.png) ![](docs/assets/02_grasps_on_rgb.png) | ![](docs/assets/03_grasps_per_object.png) ![](docs/assets/04_best_grasp_per_object.png) |
| SAM3D localized (true color) · FPose pose boxes | Mesh overlay on RGB · [Interactive 3D scene](docs/assets/scene.glb) |
| ![](docs/assets/09_sam3d_localized_truecolor.png) ![](docs/assets/10_foundationpose_boxes.png) | ![](docs/assets/11_overlay_mesh_on_rgb.png) ![](docs/assets/scene_orbit.gif) |

## Pipeline

```
Step 0: FoundationStereo    (foundation_stereo) -> depth_fs.png
Step 1: SAM3 segmentation   (sam3)             -> mask_*.png
Step 2+3: SAM3D recon       (sam3d-objects)    -> metric mesh GLB
Step 4: FoundationPose      (foundationpose)   -> T_cam_obj pose
```

## File Layout

```
perception/          config loader (YAML + env vars + logging)
pipeline.py          byte-input API orchestrator
run_pipeline.py      CLI orchestrator
run_foundationpose.py      FoundationPose wrapper (mesh centering fix)
run_sam3d_recon.py   SAM3D reconstruction
steps/               per-stage scripts (segment.py, stereo_depth.py)
grasp/               grasp generation (identity, unified, backend scripts)
scripts/             A/B test harness, VLM prompter, render gallery
envs/                conda specs, freeze/restore scripts
docs/                full documentation (Sphinx, deployable to GitHub Pages)
```

## Configuration

```bash
cp config.example.yaml config.yaml     # edit for your workstation
```

All deployment values (host, paths, conda envs, GPU, workspace, logging) are externalized.
Env vars override YAML; `--config`/`--scene` CLI flags override everything. See
[`docs/configuration.md`](docs/configuration.md) and [`config.example.yaml`](config.example.yaml).

## Environment Management

```bash
bash envs/freeze.sh      # freeze 5 conda envs -> binary archives (~32 GB)
bash envs/restore.sh     # restore in ~10 min (no compilation)
```

The `foundationpose` env uses a nightly torch that gets pruned from PyPI. The binary freeze
is the only reliable way to reproduce it. Text specs (pip freeze, conda export) are
git-tracked in `envs/frozen/`.

## Documentation

Full documentation (pipeline stages, configuration, troubleshooting, API reference):

```bash
pip install -r docs/requirements-docs.txt
python -m sphinx -b html docs/ docs/_build/html/
open docs/_build/html/index.html
```

## Testing

```bash
pip install pytest && python -m pytest tests/   # 33 tests, no GPU needed
```

## License

MIT

# Perception Pipeline

```{mermaid}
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

A real-time **perception + grasp generation** pipeline for robot manipulation research. Runs
GPU-heavy models (FoundationStereo, SAM3, SAM3D, FoundationPose, CapGrasp, GraspGen) on a
workstation, orchestrated from a laptop via SSH.

```{toctree}
:maxdepth: 2
:caption: Getting Started

getting_started
configuration
```

```{toctree}
:maxdepth: 2
:caption: Pipeline Stages

pipeline_stages
grasp_pipeline
unified_runner
```

```{toctree}
:maxdepth: 2
:caption: Deployment

INSTALL
SERVERS
freeze_restore
```

```{toctree}
:maxdepth: 1
:caption: Reference

troubleshooting
api
```

## Core Principle

**Segment once, name once, propagate everywhere.**

A single SAM3 mask id is the universal join key between localization and grasp generation.
Grasps come 100% from the real FoundationStereo depth cloud — never the reconstructed mesh.
This makes grasp misbinding structurally impossible.

## Quick Start

```bash
# 1. Configure
cp config.example.yaml config.yaml
# edit workstation.host, paths.perception_ws, paths.handeye

# 2. Perception pipeline (localization)
python run_pipeline.py \
  --rgb inputs/rgb.png \
  --ir-left inputs/ir_left.png \
  --ir-right inputs/ir_right.png \
  --cam-K inputs/cam_K.json

# 3. Grasp identity pipeline
python grasp/run_identity_pipeline.py \
  --cap captures/my_scene --render

# 4. Unified (localization + grasps, one shared mask set)
python grasp/run_unified.py \
  --cap captures/my_scene \
  --localize-mode known-mesh \
  --grasp-method capgrasp
```

## Multiple Choice Options

```{grid} 1
:gutter: 4

:::{grid-item-card} Grasp Backends
:link: grasp_pipeline
:link-type: doc

`--grasp-method capgrasp|graspgen`

**CapGrasp** (default): top-down cone at inference -> 99% within 20 deg of vertical.
20-step refiner lifts evaluator scores 2-5x.
**GraspGen**: unconstrained 6-DOF for objects where top-down is unreachable.
:::

:::{grid-item-card} Localization Modes
:link: unified_runner
:link-type: doc

`--localize-mode known-mesh|reconstruct|none`

**known-mesh**: FoundationPose with cached CAD mesh (most reliable).
**reconstruct**: SAM3D on-the-fly + FoundationPose (novel objects).
**none**: grasps only.
:::

:::{grid-item-card} Vision-Language Prompter
:link: configuration
:link-type: doc

`--vlm ollama|openai|hf`

Auto-generate object descriptions from the RGB image.
Replaces manual scene.yaml editing.
:::

:::{grid-item-card} Environment Management
:link: freeze_restore
:link-type: doc

`envs/freeze.sh` + `envs/restore.sh`

One-shot freeze and restore of all 5 conda environments.
Binary backup includes compiled pytorch3d/kaolin/nvdiffrast with sm_120 kernels.
:::
```

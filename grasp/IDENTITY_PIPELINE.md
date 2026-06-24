# Single-Identity Grasp Pipeline

Reliable, sim2real-safe grasp generation with **structurally impossible** grasp↔object misbinding.
Solves the bug where cuTAMP intended `palmolive` but the real FR3 grasped `ritz`.

## The principle

Object identity is **computed once** (a SAM mask id) and **propagated everywhere** — never
re-derived. The old failure came from each stage (FoundationPose, M2T2, DBSCAN, `associate_to_named`)
guessing identity independently, then stitching by nearest-centroid. Here:

```
ONE capture
  → FoundationStereo (dense real depth)
  → SAM3 generic masks            → {id: mask}            (WHERE — segmentation)
  → CLIP + Hungarian, closed set  → {id: name}            (WHAT  — recognition)
  → crop REAL cloud per mask      → {id: object cloud}
  → CapGrasp top-down + refine    → {id: grasps}          (grasps born tagged to id)
  → grasps_ext[name]                                       (no association step exists to get wrong)
```

The mask id is the universal join key. The reconstructed mesh (FoundationPose/SAM3D, 1–2 cm shape
error) is **only** for POMDP belief / collision / Place — it **never** touches Pick grasp geometry.
Grasps come **100 % from the real FoundationStereo cloud** → sim2real-safe.

## Why these models

- **SAM3 (`facebook/sam3`)** segments cleanly with generic prompts (`box/can/bottle`). Do **not**
  use per-name prompts for identity — SAM3 returns the most salient blob on a non-match (collapse).
- **CLIP + Hungarian** over the *closed known-object set*: joint 1:1 assignment, not per-crop argmax.
  The constraint (each object present once) carries weak scores to the right slot. No API key.
- **CapGrasp** (`--grasp-method capgrasp`, default) accepts a **top-down cone at inference**
  (`cone_axis=[0,0,-1]`) → 99 % top-down on the real partial cloud. The 20-step refiner (skipped
  by the ZMQ server) 2–5× the evaluator score.
- **GraspGen** (`--grasp-method graspgen`) is unconstrained → mostly side grasps. Use when
  top-down is IK-unreachable or the object is best grasped from the side.

## Prerequisites

**Workstation** — GPU stages run here via `ssh` (no tunnel needed; only port 22 is used). Conda
envs (names configurable in `config.yaml`):
- `sam3` — SAM3 + CLIP (`transformers`).
- `graspgen` — CapGrasp (`~/CAPGrasp`) + GraspGen (`~/GraspGen`). CapGrasp/GraspGen ZMQ servers
  are NOT required (the ssh-exec scripts load their own networks). FoundationStereo runs in its
  own env via `grasp/foundation_stereo.py`.

**Laptop** — `pip install -r requirements.txt`. `handeye_result.json` path set in `config.yaml`
(`paths.handeye`, key `T_cam_flange`).

**Capture dir** must contain: `rgb.png`, `depth_m.npy` (color-aligned), `ir_left.png`,
`ir_right.png`, `ir_K.txt`, `cam_K.json`, `robot_state.json` (`O_T_EE`).

**Scene config** — `scene.yaml` (in the capture dir, or pass `--scene`): lists `known_names`
(text = name = identity) and `generic_prompts` (for SAM3 WHERE stage). See `scene.example.yaml`.

## Run

```bash
python grasp/run_identity_pipeline.py --cap captures/<your_capture> --render
# choose grasp backend:
python grasp/run_identity_pipeline.py --cap captures/<dir> --grasp-method graspgen --render
# reuse existing FoundationStereo depth:  --skip-fs
# change score threshold (default 0.5):   --score-thresh 0.5
# explicit config/scene:                  --config config.yaml --scene scene.yaml
```

Edit the scene's object list in `scene.yaml` → `known_names` (text = name = identity). Keep one
entry per physical object; add a catch-all (e.g. `"spray bottle"`) for occluded extras so they
aren't mis-assigned.

## Output

`<cap>/grasps_ext.npz`:
- `names` — object names (object array)
- `<name>__poses` — (M,4,4) float32, **EE-frame** robot-local, sorted by confidence
- `<name>__conf` — (M,) float32

> cuTAMP injection must apply `tool_from_ee` (EE→tool) before storing in `grasps_ext`.

Intermediates also written to the capture dir: `sam3_generic.npz`, `instance_clouds.npz`,
`keep_order.json`, `clip_names.json`, and `capgrasp_refined.npz` (or `graspgen_out.npz`).

## Components

| Stage | Script | Runs on |
|---|---|---|
| FoundationStereo depth | `grasp/foundation_stereo.py` | WS (ssh) |
| SAM3 generic masks | `grasp/ws_sam3_masks.py` | WS `sam3` |
| crop cloud per mask | `grasp/build_instance_clouds_sam.py` | laptop |
| CLIP + Hungarian naming | `grasp/ws_clip_name.py` | WS `sam3` |
| CapGrasp + 20-step refine | `grasp/ws_capgrasp_refine.py` | WS `graspgen` |
| GraspGen object-centric | `grasp/ws_graspgen_infer.py` | WS `graspgen` |
| assemble grasps_ext | `grasp/run_identity_pipeline.py` | laptop |
| visualize | `grasp/render_graspgen.py` | laptop |

## Visualize

```bash
# static PNGs are written next to the capture; for interactive viser:
VISER_PORT=8100 python grasp/render_graspgen.py \
  --cap captures/<dir> --grasps _render_grasps.npz --viser
# then open http://localhost:8100  (forward the port if remote)
```

## Tuning / troubleshooting

- **Noisy grasps?** CapGrasp scores are bimodal (junk ~0, good ~0.85). Raise `--score-thresh`.
- **An object dropped?** Check the workspace bbox in `config.yaml` (`workspace:`); an object at the
  table edge can be clipped. SAM mask present but instance missing = filter clip.
- **Wrong name?** Tune `scene.yaml` `known_names` wording, or inspect `clip_names.json` `clip_score`.
- **Few top-down grasps for wide boxes** = partial single-view cloud limit; a more top-down capture
  viewpoint helps. Try `--grasp-method graspgen` for side grasps.
- **ssh stages hang?** Confirm WS reachable (`ssh <host> hostname`) and envs exist. Set up SSH key
  auth (ssh-copy-id) for non-interactive use.

# Grasp Generation Pipeline

The grasp identity pipeline produces sim2real-safe grasps with **structurally impossible**
grasp↔object misbinding. Identity is computed once (SAM mask id) and propagated — never
re-derived.

## Architecture

```text
FoundationStereo → SAM3 generic masks (WHERE)
  → CLIP + Hungarian closed-set naming (WHAT)
  → crop REAL cloud per mask
  → grasp backend (CapGrasp or GraspGen)
  → grasps_ext[name]
```

The mask id is the universal join key through all stages. The reconstructed mesh is
**never** used for grasp geometry — grasps come 100% from the real FoundationStereo cloud.

## Running

```bash
# CapGrasp (default, top-down)
python grasp/run_identity_pipeline.py \
  --cap captures/my_scene --render

# GraspGen (side grasps)
python grasp/run_identity_pipeline.py \
  --cap captures/my_scene --grasp-method graspgen --render

# Reuse existing FoundationStereo depth
python grasp/run_identity_pipeline.py \
  --cap captures/my_scene --skip-fs
```

## Stages

### 1. FoundationStereo Depth

See {doc}`pipeline_stages` Stage 0. Produces `depth_fs.png` in the capture dir.

### 2. SAM3 Generic Masks (WHERE)

**Script:** `grasp/ws_sam3_masks.py` (runs on workstation, `sam3` env)  
**Input:** `rgb.png` + `_prompts.json` (generic prompts like `["box", "can", "bottle"]`)  
**Output:** `sam3_generic.npz` — `names[]`, `masks[K,H,W]`, `scores[K]`

Generic prompts (not per-name prompts) generate masks for all objects. Identity comes from
the CLIP naming stage, not from the SAM3 prompts. The `--keep-all` flag keeps all masks per
prompt, not just the best-scoring one.

### 3. Crop Scene Cloud per Mask

**Script:** `grasp/build_instance_clouds_sam.py` (runs on laptop)  
**Input:** SAM3 masks + depth + robot state + handeye calibration  
**Output:** `instance_clouds.npz` — `inst{i}_pc` (point cloud), `inst{i}_col` (colors)

Each mask is backprojected to a robot-local point cloud using the depth image and camera
pose. Clouds are filtered by:
- **Workspace bbox**: configurable in `config.yaml` `workspace:` field
- **IoU dedup**: overlapping masks are merged (threshold: 0.4 IoU)

The `keep_order.json` file maps instance order back to original mask indices.

### 4. CLIP + Hungarian Naming (WHAT)

**Script:** `grasp/ws_clip_name.py` (runs on workstation, `sam3` env)  
**Input:** RGB + masks + known-names JSON  
**Output:** `clip_names.json` — `[{id, name, clip_score}]`

```{image} ../docs/assets/01_segmentation_naming.png
:width: 100%
:align: center
:alt: CLIP + Hungarian naming result
```

CLIP names each instance by comparing the masked RGB crop against the known object set.
**Hungarian assignment** enforces one-to-one matching (each known object gets at most one
instance), which prevents two objects from collapsing to the same name.

### 5. Grasp Generation

**Script:** `grasp/ws_capgrasp_refine.py` or `grasp/ws_graspgen_infer.py`  
**Output:** `capgrasp_refined.npz` — `inst{i}_grasps` + `inst{i}_conf`

```{dropdown} CapGrasp (default)
:icon: rocket

CapGrasp samples **top-down** grasps by constraining the approach direction to a cone
around `[0, 0, -1]`. This produces 99% top-down grasps on real partial clouds.

The 20-step **constrained refinement** (`RefineNN.improve_grasps_sampling_based_constrained`)
lifts evaluator scores 2–5× over the initial samples.

**Strengths:** Nearly all grasps are top-down (99% within 20° of vertical).  
**Weaknesses:** Objects that need side grasps (e.g., tall bottles) may have fewer valid grasps.
```

```{dropdown} GraspGen
:icon: tools

GraspGen is an unconstrained 6-DOF sampler. It produces side grasps and non-top-down
orientations that may be more reachable for certain objects.

**Strengths:** Covers side-grasp cases CapGrasp misses.  
**Weaknesses:** Fewer total grasps passing a score threshold; almost 0% top-down.
```

### 6. Assemble Grasps

**Script:** `grasp/run_identity_pipeline.py` (laptop)  
**Output:** `grasps_ext.npz`

```{image} ../docs/assets/02_grasps_on_rgb.png
:width: 100%
:align: center
:alt: CapGrasp top-down grasps on RGB
```

```{image} ../docs/assets/03_grasps_per_object.png
:width: 100%
:align: center
:alt: Per-object top-down grasps on the real cloud
```

```{image} ../docs/assets/04_best_grasp_per_object.png
:width: 100%
:align: center
:alt: Best grasp per named object
```

Final assembly: threshold by score (default 0.5), sort by confidence, and write each
object's grasps as `{name}__poses` (M,4,4) and `{name}__conf` (M,) in a single npz.

## Output Format

`grasps_ext.npz` contains:
- `names` — object array of object names
- `{name}__poses` — (M, 4, 4) float32, EE-frame robot-local, sorted by confidence
- `{name}__conf` — (M,) float32, matched to poses

```python
import numpy as np
data = np.load("captures/my_scene/grasps_ext.npz", allow_pickle=True)
names = data["names"]
poses = data[f"{names[0]}__poses"]
confs = data[f"{names[0]}__conf"]
```

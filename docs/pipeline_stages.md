# Pipeline Stages

The perception pipeline runs 4 stages in sequence, each in its own conda environment. This page
documents each stage in detail — what it does, what it expects, and what it produces.

## Stage 0: FoundationStereo Depth

**Conda env:** `foundation_stereo`  
**Script:** `steps/stereo_depth.py`  
**Input:** D415 IR stereo pair (`ir_left.png`, `ir_right.png`) + intrinsics  
**Output:** `depth_fs.png` (16-bit PNG, mm units)

FoundationStereo replaces the noisy D415 hardware depth with learned stereo depth. The model
is an iterative stereo network from NVlabs.

```{image} assets/rgb.png
:width: 60%
:align: center
:alt: Input RGB image
```

```{image} assets/depth_fs_colored.png
:width: 60%
:align: center
:alt: FoundationStereo depth (turbo colormap: near=warm, far=cool)
```

*Input RGB (top) and FoundationStereo depth (bottom, turbo colormap — warm=near, cool=far)*

### Pipeline Flow

1. Load the FoundationStereo checkpoint and config from `config.yaml paths.fs_ckpt`
2. Compute disparity from the IR pair
3. Convert disparity → metric depth: `depth = baseline * focal_length / disparity`
4. Reproject IR-frame depth into the color camera frame using `ir1_to_color` extrinsics
5. Hole filling: small gaps (up to 3px) are filled with `cv2.erode` (nearest foreground depth)
6. Save as 16-bit PNG (`mm` units)

### Fallback Behavior

If IR pair is missing or FoundationStereo fails, the pipeline falls back to hardware depth
(`depth_hw.png`). A colored depth visualization (`depth_fs_colored.png`) is also generated for
human inspection.

### Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `valid_iters` | 32 | Number of refinement iterations (higher = better quality, slower) |
| `scale` | 1.0 | Image scale factor for the IR pair |

---

## Stage 1: SAM3 Segmentation

**Conda env:** `sam3`  
**Script:** `steps/segment.py`  
**Input:** RGB image + text prompts  
**Output:** `mask_{slug}.png` (binary mask) + `crop_{slug}.png` (cropped RGB)

SAM3 (from Meta/FAIR) is an open-vocabulary segmentation model. Per-object text prompts
tell it what to find; it returns masks and bounding boxes.

```{image} ../docs/assets/01_segmentation_naming.png
:width: 100%
:align: center
:alt: SAM3 segmentation with CLIP naming
```

### How Prompts Work

Each prompt is a text description like `"black spray can"`. The pipeline tries each prompt
at `THRESHOLD=0.5`. If nothing scores above 0.5, it falls back to:

1. The original prompt at a lower threshold (`FALLBACK_THRESHOLD=0.35`)  
2. Per-object explicit fallbacks (from `scene.yaml` `fallbacks:` field)  
3. Generic shape fallbacks (`"spray can"`, `"bottle"`, `"box"`, etc.)

### Prompt Guidelines

:::{important}
Use **color + shape** descriptions, NOT brand names. `"black spray can"` scores ~0.96.
`"axe body spray"` (brand name) scores ~0.10 and triggers fallbacks.
:::

Good: `"black spray can"`, `"red cylindrical can"`, `"blue rectangular box"`  
Bad: `"axe body spray"`, `"pringles can"`, `"coca cola bottle"`

---

## Stage 2+3: SAM3D Reconstruction

**Conda env:** `sam3d-objects`  
**Script:** `run_sam3d_recon.py` (deployed to `{sam3d}/run_sam3d_recon.py`)  
**Input:** RGB + depth + per-object mask  
**Output:** `{slug}_metric_fp.glb` (canonical metric mesh, centered) + `.ply` files

SAM3D (from Meta/FAIR) reconstructs a 3D mesh of each segmented object. It uses the
full-scene FoundationStereo pointmap for metric scale reference, avoiding the 25% scale
underestimate that plagues object-only depth span approaches.

```{image} ../docs/assets/09_sam3d_localized_truecolor.png
:width: 100%
:align: center
:alt: SAM3D localized meshes rendered from capture viewpoint
```

### Scale Reference

The critical config is in `sam3d_config/pipeline_hf.yaml`:

```yaml
pointmap_normalizer:
  _target_: sam3d_objects.data.dataset.tdfy.img_and_mask_transforms.ObjectCentricSSI
  use_scene_scale: true   # uses FULL scene depth, not just object depth
```

`use_scene_scale=true` means the full-frame pointmap (including background) is used to
determine real-world scale. With FoundationStereo's dense depth (94% valid pixels), the
scale error is <1%.

### Output Files

| File | Description |
|---|---|
| `{slug}_metric_fp.glb` | Canonical mesh, metric-scaled, centered at origin (for FoundationPose) |
| `{slug}_metric.ply` | Gaussian splat in metric camera frame |
| `{slug}_raw.ply` | Gaussian splat in model canonical space |

### Known Limitations

- No nvdiffrast in the `sam3d-objects` env → `with_mesh_postprocess=False`
- The mesh decoder runs inside `inference._pipeline.run()` (not `__call__`)
- `CONDA_PREFIX` must be set as `CUDA_HOME` for gsplat JIT compilation

---

## Stage 4: FoundationPose

**Conda env:** `foundationpose`  
**Script:** `run_foundationpose.py` (deployed to `{perception_ws}/run_foundationpose.py`)  
**Input:** RGB + depth + canonical metric mesh (from SAM3D) + mask  
**Output:** `ob_in_cam/{slug}.txt` (T_cam_obj 4x4) + `aligned_meshes/{slug}_aligned.glb`

FoundationPose (from NVlabs) estimates the 6-DoF pose of a known object given its canonical
mesh, RGB, and depth. It uses SceneComplete internally for scene-level refinement.

```{image} assets/10_foundationpose_boxes.png
:width: 100%
:align: center
:alt: FoundationPose 3D bounding boxes on RGB
```

```{image} assets/11_overlay_mesh_on_rgb.png
:width: 100%
:align: center
:alt: Transparent mesh overlay on input RGB
```

### Interactive 3D

```{raw} html
<script type="module" src="https://cdn.jsdelivr.net/npm/@google/model-viewer@4.1.0/dist/model-viewer.min.js"></script>
<model-viewer src="_static/scene.glb" camera-controls auto-rotate
  camera-orbit="0deg 75deg 105%" shadow-intensity="1"
  style="width: 100%; height: 450px; background: #f8f9fa; border-radius: 8px;"
  interaction-prompt="none" loading="eager">
</model-viewer>
```

### Mesh Centering

FoundationPose's `register()` expects the mesh to be centered at the origin. The script
applies `oriented_bounds` `to_origin` before calling `est.register()`:

```python
to_origin, extents = tm.bounds.oriented_bounds(mesh)
mesh.apply_transform(to_origin)
pose = est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=15)
```

Without this centering (e.g. if mesh vertices are in camera frame, centroid at Z≈0.67m),
FoundationPose returns a garbage pose (Z≈0.039m instead of ~0.69m).

### Output

- **`ob_in_cam/{slug}.txt`**: 4x4 transformation matrix `T_cam_obj` (camera → object frame)
- **`aligned_meshes/{slug}_aligned.glb`**: the mesh transformed by the pose into camera frame

# Unified Runner

The unified runner (`grasp/run_unified.py`) combines localization and grasp generation into
one shared mask set. **One SAM3 segmentation** → CLIP names → `mask_{slug}.png` feeds both
the localization branch and the grasp branch, so the mask id is consistent everywhere.

```text
ONE capture
  → SAM3 generic masks
  → CLIP + Hungarian naming          (WHAT)
  → mask_{slug}.png                  (shared label-verified masks)
     ├── FoundationPose localization  (mesh + 6DoF pose)
     └── CapGrasp / GraspGen          (grasps on REAL cloud)
```

## Running

```bash
# Known-mesh mode (most reliable — cached CAD meshes)
python grasp/run_unified.py \
  --cap captures/my_scene \
  --localize-mode known-mesh

# Reconstruct mode (novel objects — SAM3D on the fly)
python grasp/run_unified.py \
  --cap captures/my_scene \
  --localize-mode reconstruct

# Grasps only (no localization)
python grasp/run_unified.py \
  --cap captures/my_scene \
  --localize-mode none

# Choose grasp backend
python grasp/run_unified.py \
  --cap captures/my_scene \
  --localize-mode known-mesh \
  --grasp-method graspgen
```

## Localization Modes

### known-mesh (Default)

FoundationPose runs against **cached CAD meshes** from `{perception_ws}/mesh_cache/{slug}/mesh.glb`.
Use this when objects have been scanned or modeled before — it's the most reliable mode.

The workstation must have a mesh cache directory populated for each slug:
```text
~/perception_ws/mesh_cache/
  ritz_crackers_box/mesh.glb
  pocky_box/mesh.glb
  ...
```

### reconstruct

SAM3D reconstructs the mesh on-the-fly from the FoundationStereo depth + SAM3 mask, then
FoundationPose localizes against it. Use this for novel objects that don't have cached meshes.

This mode takes longer (SAM3D reconstruction ≈ 30-60s per object) and the mesh shape error
is ~1-2 cm, but it works for any visible object.

### none

Skip localization entirely. Only the grasp pipeline runs. Use this when you only need grasps
and don't need 3D poses.

## Output

The unified runner writes a `perception/` bundle in the capture dir:

```text
<cap>/perception/
  poses/              ob_in_cam/{slug}.txt (4x4 T_cam_obj)
  aligned_meshes/     {slug}_aligned.glb
  recon_meshes/       SAM3D meshes (reconstruct mode)
  track_vis/          FoundationPose debug visualizations
  masks/              mask_{slug}.png copies
  grasps_ext.npz      grasps keyed by slug
  manifest_{mode}.json  unified manifest
  pose_boxes.png      3D bounding boxes on RGB
  camview_splat.png   SAM3D meshes rendered from capture viewpoint
```

```{image} ../docs/assets/07_localization_vs_rgb.png
:width: 100%
:align: center
:alt: Localization fidelity - RGB vs SAM3D localized meshes
```

```{image} ../docs/assets/08_grasp_reprojected.png
:width: 100%
:align: center
:alt: CapGrasp grasps reprojected on RGB
```

```{image} ../docs/assets/11_overlay_mesh_on_rgb.png
:width: 100%
:align: center
:alt: Transparent mesh overlay on input RGB
```

The `manifest_{mode}.json` contains a structured summary:
```json
[
  {
    "slug": "ritz_crackers_box",
    "name": "ritz crackers box",
    "n_grasps": 116,
    "localized": true,
    "T_cam_obj": [[...], [...], [...], [...]]
  },
  ...
]
```

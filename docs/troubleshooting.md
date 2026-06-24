# Troubleshooting

Common failure modes and their fixes.

## Perception Pipeline

### FoundationStereo fails with "cannot import name 'InputPadder'"

The FoundationStereo repo renamed `InputPader` to `InputPadder` (double d). Ensure you're
using the updated script: `steps/stereo_depth.py` imports `InputPadder` (two d's).

```bash
# The fix is in the shipped stereo_depth.py:
grep "InputPadder" steps/stereo_depth.py
```

### SAM3 segmentation returns wrong object

SAM3 brand-name prompts score very low (~0.10). Use **color + shape** descriptions instead:

```{list-table}
:header-rows: 1
:widths: 30 30 40

* - Wrong (brand name)
  - Score
  - Right (color + shape)
* - `"axe body spray"`
  - 0.10
  - `"black spray can"` → 0.96
* - `"pringles can"`
  - 0.08
  - `"red cylindrical container"` → 0.91
* - `"coca cola bottle"`
  - 0.11
  - `"green plastic bottle"` → 0.87
```

### SAM3 segmentation finds no objects

- Check that the `--prompts` argument is a **file path**, not an inline JSON string
  (the `segment.py` script reads it as a path)
- Lower `THRESHOLD` in `steps/segment.py` (default 0.5)
- Check if the image format is correct (RGB, not RGBA)

### FoundationPose returns Z ≈ 0.03m (garbage pose)

The mesh is not centered at the origin. `run_foundationpose.py` applies
`oriented_bounds` `to_origin` before registration, but if you're calling FoundationPose
directly, make sure to center the mesh first:

```python
import trimesh
mesh = trimesh.load("mesh.glb")
to_origin, _ = trimesh.bounds.oriented_bounds(mesh)
mesh.apply_transform(to_origin)
pose = est.register(...)
```

### SAM3D reconstruction fails to produce a mesh

- Ensure `with_mesh_postprocess=False` (nvdiffrast not installed in `sam3d-objects` env)
- Check that `CONDA_PREFIX` is set (gsplat JIT needs `CUDA_HOME`)
- The `cwd` must be the `sam-3d-objects` checkout (config files use relative paths)
- FoundationStereo depth may have too many zeros (fill with median depth before passing
  to SAM3D)

### `run_pipeline.py` creates experiment dir but FoundationStep/FPSteps fail

- **`--depth` flag**: If you already have `depth_fs.png`, pass it with `--depth path/to/depth_fs.png`
  to skip FoundationStereo
- **`cam_K.txt` missing**: The pipeline now generates it from `cam_K.json` automatically,
  but if you see a "file not found" for `cam_K.txt`, ensure the input has `cam_K.json`
- **Experiment dir already exists**: Use a new `--exp-id` or delete the old one

## Grasp Pipeline

### No grasps generated (all scores below threshold)

- Lower `--score-thresh` (default 0.5)
- CapGrasp scores are bimodal: most are junk (~0) or good (~0.85). If all are junk,
  the point cloud may be too sparse or noisy
- Check the workspace bbox in `config.yaml` — objects at the edge of the workspace
  may be clipped

### An object detected by SAM3 doesn't appear in grasps

- The workspace bbox in `config.yaml` may clip it out
- The instance cloud may have too few points (< 100 by default)
- Check `keep_order.json` to see if the mask was filtered by IoU dedup

### Grasps are side-oriented instead of top-down (CapGrasp)

CapGrasp uses a top-down cone (`cone_axis=[0,0,-1]`). If objects are captured from an
angle, the cone constraint may produce side grasps. Try:

- A more top-down capture viewpoint
- Switch to `--grasp-method graspgen` for unconstrained 6-DOF sampling

### Different objects get the same name

CLIP + Hungarian assignment enforces 1:1 matching, but if two objects are very similar
(e.g., two identical boxes), they may get swapped. Ensure the `known_names` in `scene.yaml`
are distinctive.

## Environment

### `conda-pack` fails with "editable packages"

Envs with `pip install -e` packages (sam3, sam3d_objects, FoundationPose) need the
`--ignore-editable-packages` flag:

```bash
conda-pack -n sam3 -o sam3.tar.gz --ignore-editable-packages
```

The unpacked env needs `pip install -e` re-run for these packages (done automatically by
`restore.sh`).

### PyTorch nightly not found (foundationpose)

The `foundationpose` env requires `torch==2.12.0.dev20260407+cu128`. Nightlies get pruned
from PyPI after ~3 months. If the exact wheel is unavailable:

```bash
# Try the latest nightly:
pip install --pre torch torchvision torchaudio \
    --extra-index-url https://download.pytorch.org/whl/nightly/cu128

# Or use the binary freeze (envs/restore.sh)
```

### `sm_120` not in CUDA arch list

The `foundationpose` and `sam3d-objects` envs ship with `sm_120` support in the pre-built
torch wheels. If building from source:

```bash
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0;12.0"
```

The `setup.sh` script sets this automatically.

### CUDA out of memory

The pipeline defaults to GPU 0 (`CUDA_VISIBLE_DEVICES=0`). If other users occupy it:

```bash
export CUDA_VISIBLE_DEVICES=1   # or 2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### Xformers crash on Blackwell (sm_120)

The Hopper flash-attn kernel crashes on Blackwell. The pipeline disables xformers via
`XFORMERS_DISABLED=1` in the GPU env. If you see flash-attn crashes, ensure this flag
is set:
```bash
export XFORMERS_DISABLED=1
```

## SSH / Network

### SSH connection hangs or times out

```bash
# Test basic connectivity
ssh <host> hostname

# If it hangs, check VPN connection and firewall rules
# Only port 22 needs to be open (not ZMQ ports)
```

Add `ServerAliveInterval 30` to your `~/.ssh/config` to prevent long-running GPU
inferences from dropping the connection.

### SCP fails with "no matches found: *.png"

The `scp` glob is being expanded locally by zsh. Quote the remote path:

```bash
scp 'user@host:~/path/*.png' /local/dir/
```

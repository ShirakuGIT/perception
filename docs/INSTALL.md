# Installation Guide — Perception Pipeline

**Target hardware:** NVIDIA Blackwell GPU (RTX PRO 6000 / RTX 5090 / sm_120) — also works on Ampere/Hopper  
**Tested on:** Ubuntu 22.04/24.04 · CUDA 12.8/13.x · 3× RTX PRO 6000 Blackwell  
**Python:** 3.10–3.12 (env-specific, see below)

> This guide assumes a two-machine setup: a **GPU workstation** (runs the heavy models) and a
> **laptop/controller** (orchestrates via SSH). The workstation needs the GPU + conda envs; the
> laptop only needs Python + `pip install -r requirements.txt`. All deployment-specific paths
> (workstation host, conda locations, repo paths, tabletop workspace bbox) live in
> `config.yaml` — copy `config.example.yaml` to `config.yaml` and edit. Env vars override YAML.

---

## Quick Start (Automated)

```bash
# 1. Clone this repo onto the workstation (and/or laptop)
git clone https://github.com/ntu-arg/perception.git ~/perception_ws/pipeline_server
cd ~/perception_ws/pipeline_server

# 2. Run the bootstrap script on the workstation (takes ~60-90 min on first install)
chmod +x setup.sh
./setup.sh

# 3. Download model weights manually (see "Model Checkpoints" below)

# 4. Configure: copy the example config and edit for your workstation
cp config.example.yaml config.yaml
$EDITOR config.yaml     # set workstation.host, paths.perception_ws, paths.handeye

# 5. (Laptop) install orchestrator deps
pip install -r requirements.txt

# 6. Run
python run_pipeline.py \
  --rgb inputs/rgb.png \
  --ir-left inputs/ir_left.png \
  --ir-right inputs/ir_right.png \
  --cam-K inputs/cam_K.json \
  --prompts '[{"name": "black spray can", "fallbacks": ["spray can", "aerosol can"]}]'
```

---

## Configuration

All deployment-specific values are externalized via `perception/config.py`:

| Source | What | Precedence |
|---|---|---|
| `config.yaml` | Workstation host, conda paths, repo paths, GPU env, workspace bbox | lowest |
| Env vars (`PERCEPTION_*`) | Override any single field | overrides YAML |
| `--config` / `--scene` CLI flags | Explicit file path | highest |

Copy `config.example.yaml` → `config.yaml` and edit. Most users only need to change:
- `workstation.host` — your SSH destination (`user@ip` or `user@hostname`)
- `paths.perception_ws` — where the GPU repos live on the workstation
- `paths.handeye` — path to your hand-eye calibration JSON (key `T_cam_flange`)

Per-scene object lists (known names, generic prompts, localization prompts) go in `scene.yaml`,
searched in the capture dir, then cwd. See `scene.example.yaml`.

---

## System Prerequisites (workstation)

```bash
# Verify CUDA and driver
nvidia-smi              # should show Driver 590+ and CUDA 12.x/13.x
nvcc --version          # should show release 12.x or 13.x

# Install Miniconda (if not present)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p ~/miniconda3
echo 'export PATH="$HOME/miniconda3/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

---

## Blackwell GPU (sm_120) — Critical Notes

| Issue | Root Cause | Fix Applied in Pipeline |
|-------|-----------|------------------------|
| OOM on GPU 1/2 | Other users' jobs occupying 47–57 GB | `CUDA_VISIBLE_DEVICES=0` forced in `pipeline.py` |
| gsplat JIT compile fails | `cuda_runtime.h` not found | `CUDA_HOME=$CONDA_PREFIX` set via `conda run` |
| xformers flash-attn crash | Hopper kernel not compiled for sm_120 | `XFORMERS_DISABLED=1` set in `foundation_stereo` calls |
| spconv CUDA mismatch | spconv-cu121 binary, but torch cu128 | Compatible — CUDA driver is backward compatible |
| pytorch3d/kaolin build | sm_120 not in default arch list | `TORCH_CUDA_ARCH_LIST` set to include `12.0` in `setup.sh` |

### PyTorch CUDA wheels

All envs use **cu128** wheels (CUDA 12.8) — these work with CUDA 13.x drivers (backward compatible):

```
torch==2.7.0+cu128   # foundation_stereo, sam3d-objects
torch==2.10.0+cu128  # sam3
torch==2.12.0.dev+cu128  # foundationpose (nightly)
```

Install URL: `--extra-index-url https://download.pytorch.org/whl/cu128`

---

## Environment Details

### 1. `foundation_stereo` — Stereo depth estimation

- **Python 3.11**, torch 2.7.0+cu128
- **Repo:** `NVlabs/FoundationStereo`
- **Input:** Left IR + Right IR images (D415 stereo pair)
- **Output:** 16-bit depth PNG (metric, mm units)
- **Key packages:** omegaconf, timm, einops, xformers (disabled for Blackwell)

```bash
conda create -n foundation_stereo python=3.11 -y
conda activate foundation_stereo
pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 \
    --extra-index-url https://download.pytorch.org/whl/cu128
pip install -r envs/requirements_foundation_stereo.txt
git clone --depth=1 https://github.com/NVlabs/FoundationStereo.git ~/perception_ws/FoundationStereo
```

### 2. `sam3` — Open-vocabulary segmentation

- **Python 3.12**, torch 2.10.0+cu128
- **Repo:** `facebookresearch/sam3`
- **Input:** RGB image + text prompts
- **Output:** Per-object binary masks
- **Key packages:** transformers 5.8, flash_attn_3, timm, einops

```bash
conda create -n sam3 python=3.12 -y
conda activate sam3
pip install torch==2.10.0+cu128 torchvision==0.25.0+cu128 \
    --extra-index-url https://download.pytorch.org/whl/cu128
pip install -r envs/requirements_sam3.txt
git clone --depth=1 https://github.com/facebookresearch/sam3.git ~/perception_ws/sam3
pip install -e ~/perception_ws/sam3
```

### 3. `sam3d-objects` — 3D object reconstruction

- **Python 3.11**, torch 2.7.0+cu128, spconv-cu121 (CUDA 12.1 binary)
- **Repo:** `facebookresearch/sam-3d-objects`
- **Input:** RGB image (RGBA with mask) + full-scene FoundationStereo pointmap
- **Output:** Metric `.glb` mesh centered at origin (for FoundationPose)
- **Key packages:** gsplat 1.5.3, spconv-cu121 2.3.8, pytorch3d 0.7.9, moge 1.0.0
- **Critical env var:** `CUDA_HOME=$CONDA_PREFIX` (set automatically by `conda run`)

```bash
conda create -n sam3d-objects python=3.11 -y
conda activate sam3d-objects
conda install -c conda-forge cuda-toolkit=12.1 -y   # provides CUDA_HOME for gsplat JIT
pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 \
    --extra-index-url https://download.pytorch.org/whl/cu128
pip install spconv-cu121==2.3.8
pip install -r envs/requirements_sam3d_objects.txt

# pytorch3d (try pre-built wheel first)
pip install "pytorch3d @ https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py311_cu128_pyt270/pytorch3d-0.7.9-cp311-cp311-linux_x86_64.whl" \
    || (git clone https://github.com/facebookresearch/pytorch3d.git ~/perception_ws/pytorch3d && \
        cd ~/perception_ws/pytorch3d && git checkout v0.7.9 && \
        FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0;10.0;12.0" pip install -e .)

git clone --depth=1 https://github.com/facebookresearch/sam-3d-objects.git ~/perception_ws/sam-3d-objects
pip install -e ~/perception_ws/sam-3d-objects

# Copy our fixed pipeline.yaml (model_kwargs fix — required)
cp sam3d_config/pipeline_hf.yaml ~/perception_ws/sam-3d-objects/checkpoints/hf/pipeline.yaml
```

> **pipeline.yaml fix:** The upstream `sam-3d-objects/checkpoints/hf/pipeline.yaml` passes `encoder`, `output_mask`, `split_head` as top-level kwargs that get forwarded to `hf_hub_download()` → `TypeError`. Our `sam3d_config/pipeline_hf.yaml` moves them under `model_kwargs:` — **must be copied before first run**.

### 4. `foundationpose` — 6DoF pose estimation

- **Python 3.10**, torch nightly (2.12.0.dev cu128)
- **Repo:** `NVlabs/FoundationPose` (includes SceneComplete)
- **Input:** RGB image + depth image + canonical metric mesh (from SAM3D)
- **Output:** T_cam_obj (4×4 float matrix, `.txt`)
- **Key packages:** warp-lang 1.0.2, nvdiffrast 0.4.0, trimesh 4.2.2, pytorch3d 0.7.9

```bash
conda create -n foundationpose python=3.10 -y
conda activate foundationpose
pip install --pre torch torchvision torchaudio \
    --extra-index-url https://download.pytorch.org/whl/nightly/cu128
pip install -r envs/requirements_foundationpose.txt

git clone --depth=1 https://github.com/NVlabs/FoundationPose.git ~/perception_ws/FoundationPose
pip install -e ~/perception_ws/FoundationPose

# pytorch3d for foundationpose (py310 source build)
cd ~/perception_ws/pytorch3d && git checkout v0.7.9
FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0;10.0;12.0" pip install -e .
```

---

## Model Checkpoints

### FoundationStereo
Download `model_best_bp2.pth` from the [FoundationStereo releases page](https://github.com/NVlabs/FoundationStereo/releases).

```
~/perception_ws/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth
```

### FoundationPose
Download weights from the [FoundationPose README](https://github.com/NVlabs/FoundationPose) (Google Drive links).

```
~/perception_ws/FoundationPose/weights/
    pose_model.pth
    refine_model.pth
```

### SAM3 
Auto-downloaded from HuggingFace on first run (`facebook/sam3`). Cached in `~/perception_ws/sam3/checkpoints/`.

### MoGe depth model (for SAM3D)
Auto-downloaded from HuggingFace on first run (`ruicheng/moge-vitl`). Cached in `~/.cache/huggingface/`.

---

## Camera Calibration Files

Pipeline expects `cam_K.json` with:

```json
{
  "fx": 616.0, "fy": 616.0, "cx": 326.0, "cy": 240.0,
  "width": 640, "height": 480,
  "ir1_to_color": {
    "rotation": [[1,0,0],[0,1,0],[0,0,1]],
    "translation": [0.015, 0, 0]
  }
}
```

IR stereo K in `ir_K.txt` (FoundationStereo format):

```
fx 0 cx 0 fy cy 0 0 1
baseline_in_metres
```

---

## Directory Layout (post-setup)

```
~/perception_ws/
├── FoundationStereo/          # NVlabs stereo depth repo
├── sam3/                      # Facebook SAM3 segmentation repo
├── sam-3d-objects/            # Facebook SAM3D reconstruction repo
│   ├── run_sam3d_recon.py   ← copied from this repo
│   └── checkpoints/hf/pipeline.yaml   ← patched model_kwargs fix
├── FoundationPose/            # NVlabs pose estimation repo
├── pytorch3d/                 # Built from source
├── pipeline_server/           # This repo
│   ├── pipeline.py            # 4-step orchestrator (server-side)
│   ├── run_pipeline.py        # Multi-object entry point (new)
│   ├── run_foundationpose.py           # FoundationPose with mesh centering fix
│   ├── run_sam3d_recon.py  # SAM3D+FS reconstruction script
│   ├── steps/                 # Per-step scripts
│   ├── sam3d_config/          # Fixed pipeline.yaml
│   └── envs/                  # Requirements files + this guide
└── experiments/               # Output data
    └── {exp_id}/
        ├── inputs/            # rgb.png, ir_left.png, depth_fs.png, cam_K.json
        ├── segmentation/      # mask_{slug}.png
        ├── recon_sam3d/       # {slug}_metric_fp.glb, {slug}_metric.ply
        ├── reconstruction/    # {slug}_true_metric.glb (for FP)
        ├── ob_in_cam/         # {slug}.txt (T_cam_obj 4x4)
        └── aligned_meshes/    # {slug}_aligned.glb
```

---

## Troubleshooting

### `cuda_runtime.h: No such file` (gsplat JIT)
```bash
# Cause: CUDA_HOME not set; gsplat JIT needs cuda headers
# Fix: always run sam3d-objects via conda run (sets CONDA_PREFIX = CUDA_HOME)
conda run -n sam3d-objects python run_sam3d_recon.py ...
# Or manually: export CUDA_HOME=$(conda run -n sam3d-objects python -c "import sys; print(sys.prefix)")
```

### `hf_hub_download() got unexpected keyword argument 'encoder'`
```bash
# Cause: upstream pipeline.yaml passes model kwargs at wrong level
# Fix: copy our patched version
cp sam3d_config/pipeline_hf.yaml ~/perception_ws/sam-3d-objects/checkpoints/hf/pipeline.yaml
```

### `ModuleNotFoundError: No module named 'nvdiffrast'` (SAM3D)
```bash
# Cause: nvdiffrast not installed in sam3d-objects env; mesh post-processing unavailable
# Fix: already handled — pipeline uses with_mesh_postprocess=False (no effect on quality)
```

### FoundationPose reports Z=0.039m (wrong depth)
```bash
# Cause: mesh vertices in camera frame (not centered at origin); FP expects canonical mesh
# Fix: already applied in run_foundationpose.py — applies to_origin centering before est.register()
# Symptom confirmed: FastSAM3D true_metric.glb has centroid Z≈0.67m (actual object depth)
```

### OOM on GPU 1/2
```bash
# Cause: other workstation users occupying GPU 1/2 (47–57 GB each)
# Fix: CUDA_VISIBLE_DEVICES=0 set in pipeline.py and run_pipeline.py
# Override: set PERCEPTION_GPU=1 env var to use GPU 1 instead
```

### SAM3 prompt gives wrong segmentation (matches wrong object)
```bash
# Cause: brand names (e.g. "axe body spray") score <0.1 → generic fallbacks match largest object
# Fix: use color+shape prompts: "black spray can", "red cylindrical container", etc.
# Rule: always include color AND shape/type in the primary prompt
```

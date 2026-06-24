# Getting Started

This guide walks you from zero to running the pipeline on your workstation.

## Prerequisites

**Hardware:**
- NVIDIA GPU with at least 24 GB VRAM (tested on RTX PRO 6000 Blackwell, A100, RTX 4090)
- CUDA 12.8+ driver (13.x works too — backward compatible)
- Ubuntu 22.04 or 24.04 (other Linux distros likely work)

**Software:**
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) (for GPU environment management)
- A workstation that can run the GPU models (see {doc}`SERVERS`)
- A laptop/controller for orchestration (SSH access to the workstation)

**Network:**
- The laptop needs SSH (port 22) access to the workstation
- GPU ports (ZMQ 5556/5557/5558) are NOT required — all GPU work uses the **ssh-exec** pattern

## Installation

There are two paths. Use the **fast path** if you have a frozen backup from a prior setup; use
the **slow path** for a fresh install.

### Fast Path (recommended, ~10 min)

If you have frozen environment archives (`~/perception_ws/env_backups/*.tar.gz`):

```bash
bash envs/restore.sh
```

This unpacks pre-compiled environments including pytorch3d, kaolin, and nvdiffrast with
sm_120 CUDA kernels — zero compilation needed.

### Slow Path (from source, ~60–90 min)

```bash
# Clone the repo onto the workstation
git clone https://github.com/ntu-arg/perception.git ~/perception_ws/pipeline_server
cd ~/perception_ws/pipeline_server

# Run the bootstrap script
chmod +x setup.sh
./setup.sh
```

The script creates 5 conda environments and compiles pytorch3d + kaolin from source
(~20 min each for the source builds).

## Configuration

```bash
cp config.example.yaml config.yaml
$EDITOR config.yaml
```

At minimum, set:
- `workstation.host` — your SSH destination (`user@hostname` or `user@ip`)
- `paths.perception_ws` — where the GPU repos live on the workstation
- `paths.handeye` — path to your hand-eye calibration JSON (key `T_cam_flange`)

See {doc}`configuration` for the full reference.

## Model Checkpoints

| Model | Location | How to Get |
|---|---|---|
| FoundationStereo | `{perception_ws}/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth` | Manual download from [NVlabs releases](https://github.com/NVlabs/FoundationStereo/releases) (~3.3 GB) |
| FoundationPose | `{perception_ws}/FoundationPose/weights/` | Manual download from [FoundationPose README](https://github.com/NVlabs/FoundationPose) (GDrive links) |
| SAM3 | HuggingFace cache (`facebook/sam3`) | Auto-downloaded on first run |
| MoGe | HuggingFace cache (`ruicheng/moge-vitl`) | Auto-downloaded on first run |
| CapGrasp | `~/CAPGrasp/checkpoints_2d/` | Manual download (check `config.yaml paths.capgrasp_ckpt`) |
| GraspGen | `~/GraspGenModels/checkpoints/` | Manual download (check `config.yaml paths.graspgen_cfg`) |

## Test Your Setup

### Run the Perception Pipeline

```bash
python run_pipeline.py \
  --rgb path/to/rgb.png \
  --ir-left path/to/ir_left.png \
  --ir-right path/to/ir_right.png \
  --cam-K path/to/cam_K.json \
  --prompts '[{"name":"black spray can","fallbacks":["spray can"]}]'
```

If you have a FoundationStereo checkpoint, the pipeline will refine the depth. Otherwise it
falls back to hardware depth. If you already have `depth_fs.png`, reuse it:

```bash
python run_pipeline.py \
  --rgb path/to/rgb.png --cam-K path/to/cam_K.json \
  --depth path/to/depth_fs.png \
  --prompts '[...]'
```

### Run the Grasp Identity Pipeline

```bash
python grasp/run_identity_pipeline.py \
  --cap captures/my_scene \
  --render --grasp-method capgrasp
```

### Run Unit Tests

```bash
pip install -r requirements.txt
python -m pytest tests/
```

(33 tests, no GPU needed.)

## Laptop Dependencies

The laptop (orchestrator) only needs a minimal Python environment:

```bash
pip install -r requirements.txt
```

This installs numpy, scipy, pyyaml, matplotlib, trimesh, and imageio. No GPU packages
are needed on the laptop — all GPU work runs on the workstation via SSH.

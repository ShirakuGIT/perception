# Configuration

All deployment-specific values are externalized via `perception/config.py`. The configuration
is loaded from three sources (in increasing precedence):

1. **`config.yaml`** — YAML file (lowest precedence)
2. **Environment variables** — `PERCEPTION_*` vars override YAML
3. **CLI flags** — `--config` / `--scene` on each command (highest precedence)

## Config File

Copy `config.example.yaml` to `config.yaml` and edit for your workstation. Most users only
need to change three fields:

```yaml
workstation:
  host: user@your-workstation     # ssh destination
paths:
  perception_ws: /home/user/perception_ws     # where GPU repos live
  handeye: /path/to/handeye.json  # hand-eye calibration
```

### Full Reference

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Section
     - Key
     - Description
   * - ``workstation``
     - ``host``
     - SSH destination (``user@host``). Env: ``PERCEPTION_WS_HOST``
   * -
     - ``remote_tmp``
     - Scratch dir on the workstation for SSH-exec. Env: ``PERCEPTION_WS_TMP``
   * - ``paths``
     - ``perception_ws``
     - Root of the GPU repos. Env: ``PERCEPTION_WS_ROOT``
   * -
     - ``conda``
     - Path to the conda binary. Env: ``PERCEPTION_CONDA``
   * -
     - ``handeye``
     - Hand-eye calibration JSON (key ``T_cam_flange``). Env: ``PERCEPTION_HANDEYE``
   * -
     - ``foundation_stereo``
     - FoundationStereo repo dir. Default: ``{perception_ws}/FoundationStereo``
   * -
     - ``foundation_pose_repo``
     - FoundationPose repo dir. Default: ``{perception_ws}/FoundationPose``
   * -
     - ``foundation_pose_module``
     - FoundationPose Python module path. Default: ``{perception_ws}/SceneComplete/scenecomplete/modules/FoundationPose``
   * -
     - ``sam3d``
     - SAM3D repo dir. Default: ``{perception_ws}/sam-3d-objects``
   * -
     - ``run_fp``
     - FoundationPose wrapper script. Default: ``{perception_ws}/run_foundationpose.py``
   * -
     - ``run_sam3d``
     - SAM3D reconstruction script. Default: ``{sam3d}/run_sam3d_recon.py``
   * -
     - ``fs_ckpt``
     - FoundationStereo checkpoint. Default: ``{foundation_stereo}/pretrained_models/23-51-11/model_best_bp2.pth``
   * -
     - ``capgrasp_ckpt``
     - CapGrasp checkpoint dir. Default: ``~/CAPGrasp/checkpoints_2d/checkpoints_2d``
   * -
     - ``graspgen_root``
     - GraspGen repo dir. Default: ``~/GraspGen``
   * -
     - ``graspgen_cfg``
     - GraspGen config YAML. Default: ``~/GraspGenModels/checkpoints/graspgen_franka_panda.yml``
   * - ``conda_envs``
     - ``foundation_stereo``, ``sam3``, etc.
     - Conda environment names. Override if you use different names.
   * - ``gpu``
     - ``device``
     - ``CUDA_VISIBLE_DEVICES``. Default: ``"0"``. Env: ``CUDA_VISIBLE_DEVICES``
   * -
     - ``cuda_home``
     - ``CUDA_HOME`` for gsplat JIT. Default: ``/usr/local/cuda-13.0``. Env: ``CUDA_HOME``
   * -
     - ``xformers_disabled``
     - Disable xformers (required for Blackwell sm_120). Default: ``true``. Env: ``XFORMERS_DISABLED``
   * - ``workspace``
     -
     - ``[xmin, ymin, zmin, xmax, ymax, zmax]`` tabletop crop in robot-base frame.
```

## Scene File

Per-scene object lists live in `scene.yaml`, searched in the capture dir then cwd:

```yaml
# Closed-set object names for CLIP + Hungarian assignment
known_names:
  - ritz crackers box
  - black spray can
  - green shampoo bottle

# Generic SAM3 prompts (WHERE stage)
generic_prompts:
  - box
  - can
  - bottle

# Localization prompts (for run_pipeline.py)
prompts:
  - name: black spray can
    fallbacks: [spray can, aerosol can]
  - name: red cracker box
    fallbacks: [cardboard box, rectangular box]
```

See `scene.example.yaml` for a complete example.

## VLM Auto-Prompter

Instead of manually writing `scene.yaml`, have a Vision-Language Model look at the image
and generate the object list automatically:

```bash
# Generate prompts and save as scene.yaml
python scripts/vlm_generate_prompts.py \
  --rgb captures/my_scene/rgb.png \
  --out captures/my_scene/scene.yaml \
  --backend ollama

# Or pipe directly into the pipeline
python run_pipeline.py \
  --rgb inputs/rgb.png --cam-K cam_K.json \
  --vlm ollama        # auto-generated prompts
```

Supported backends:

| Backend | Model | Requirements |
|---|---|---|
| `ollama` (default) | LLaVA (`llava`) | `pip install ollama && ollama pull llava` |
| `openai` | GPT-4o (`gpt-4o`) | `pip install openai && export OPENAI_API_KEY=...` |
| `hf` | Qwen2-VL-7B | Runs in the `sam3` conda env (has transformers) |

The VLM returns color+shape descriptions (e.g. `"black spray can"` not `"Axe"`) which are
compatible with SAM3's prompt format and avoid the brand-name scoring issue.

## Environment Variables

All config fields can be overridden with environment variables. The most useful ones:

```bash
export PERCEPTION_WS_HOST="user@workstation"
export PERCEPTION_HANDEYE="/path/to/handeye.json"
export PERCEPTION_WS_ROOT="/home/user/perception_ws"
export CUDA_VISIBLE_DEVICES="1"        # use GPU 1 instead of GPU 0
export PERCEPTION_WORKSPACE="0.0,-0.6,0.02,0.55,0.25,0.4"
```

See `perception/config.py` for the complete list of env vars and their YAML counterparts.

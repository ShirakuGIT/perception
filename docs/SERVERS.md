# Workstation servers & GPU execution

All GPU work runs on the workstation (configured in `config.yaml` → `workstation.host`). From a
laptop on a VPN, **only ssh (port 22) is typically routed** — ZMQ ports are NOT directly
reachable. Two ways to use the GPU stages:

1. **ssh-exec (recommended, no tunnel):** scp inputs → WS `remote_tmp`, run the script over
   `ssh`, scp results back. This is how `grasp/run_identity_pipeline.py` and
   `grasp/foundation_stereo.py` work. Set up SSH key auth (ssh-copy-id) for non-interactive use.
2. **ZMQ server + tunnel** (only if you want a persistent server): open a tunnel
   `ssh -L <port>:localhost:<port> <host> -N -f`, then connect to `localhost:<port>`.

## Conda envs (workstation — names configurable in config.yaml)

| Env | Used for |
|---|---|
| `foundation_stereo` | FoundationStereo depth |
| `sam3` | SAM3 segmentation + CLIP naming (`transformers`) |
| `sam3d-objects` | SAM3D reconstruction |
| `foundationpose` | FoundationPose localization |
| `graspgen` | CapGrasp (`~/CAPGrasp`) + GraspGen (`~/GraspGen`) |

## ZMQ servers (start once per session; only needed for the tunnel path)

> The reference server scripts were removed from this repo (the ssh-exec path is the default).
> If you want a persistent ZMQ server, use the upstream launchers in `~/CAPGrasp` / `~/GraspGen`
> on the workstation.

```bash
# CapGrasp (port 5557) — lives in ~/CAPGrasp on WS
ssh <host>
conda activate graspgen && cd ~/CAPGrasp && python capgrasp_zmq_server.py --port 5557

# GraspGen (port 5556) — lives in ~/GraspGen on WS
cd ~/GraspGen && python client-server/graspgen_server.py \
  --gripper_config ~/GraspGenModels/checkpoints/graspgen_franka_panda.yml --host 0.0.0.0 --port 5556
```

> The grasp pipeline (`grasp/run_identity_pipeline.py`) does **not** need the ZMQ servers — it
> ssh-execs `grasp/ws_*.py` which load their own networks. The servers are an alternative for
> interactive/tunnel use.

## ssh-exec scripts (run ON the workstation, invoked from laptop)

| Script | Env | Purpose |
|---|---|---|
| `grasp/ws_sam3_masks.py` | `sam3` | SAM3 text-prompt masks |
| `grasp/ws_clip_name.py` | `sam3` | CLIP + Hungarian naming (closed set) |
| `grasp/ws_capgrasp_refine.py` | `graspgen` | CapGrasp top-down cone + 20-step refine |
| `grasp/ws_graspgen_infer.py` | `graspgen` | GraspGen object-centric (`--grasp-method graspgen`) |

Checkpoints: CapGrasp `~/CAPGrasp/checkpoints_2d/...` (path in `config.yaml` →
`paths.capgrasp_ckpt`); GraspGen `~/GraspGenModels/checkpoints/graspgen_franka_panda*` (path in
`config.yaml` → `paths.graspgen_cfg`). SAM3 `facebook/sam3` (HF cache).
CLIP `openai/clip-vit-large-patch14` (HF cache).

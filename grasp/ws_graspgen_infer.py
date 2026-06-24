"""Runs on the WORKSTATION (graspgen conda env) via ssh-exec. Stage 2 of single-identity pipeline.

Reads per-instance object clouds (robot-local), runs GraspGen object-centric inference on EACH
crop separately, writes id-tagged grasps. Because each crop is one instance, grasps are born
bound to that id — no centroid association exists to mis-bind.

Frame: input clouds are robot-local. GraspGen is run on the mean-CENTERED cloud (as in the
NVIDIA demo); grasp translations are shifted back by +mean -> grasps returned in robot-local.

Paths come from env vars (set by the orchestrator from config.yaml):
  PERCEPTION_GRASPGEN_ROOT : ~/GraspGen (the repo, for the `grasp_gen` package)
  PERCEPTION_GRASPGEN_CFG   : ~/GraspGenModels/checkpoints/graspgen_franka_panda.yml
"""
import argparse
import os
import sys

import numpy as np

GRASPGEN_ROOT = os.environ.get("PERCEPTION_GRASPGEN_ROOT", os.path.expanduser("~/GraspGen"))
sys.path.insert(0, GRASPGEN_ROOT)
import torch
from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg

CFG = os.environ.get("PERCEPTION_GRASPGEN_CFG",
                     os.path.expanduser("~/GraspGenModels/checkpoints/graspgen_franka_panda.yml"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--num-grasps", type=int, default=200)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--cfg", default=CFG)
    args = ap.parse_args()

    d = np.load(args.in_npz, allow_pickle=True)
    n = int(d["n_inst"][0])
    cfg = load_grasp_cfg(args.cfg)
    sampler = GraspGenSampler(cfg)
    print(f"[ws-gg] gripper={cfg.data.gripper_name}  instances={n}", flush=True)

    out = {}
    for i in range(n):
        pc = d[f"inst{i}_pc"].astype(np.float32)
        if len(pc) < 20:
            print(f"[ws-gg] inst{i}: only {len(pc)} pts, skip", flush=True)
            continue
        mean = pc.mean(0)
        pc_c = pc - mean                                  # center (demo convention)
        try:
            grasps, conf = GraspGenSampler.run_inference(
                pc_c, sampler, grasp_threshold=args.threshold,
                num_grasps=args.num_grasps, remove_outliers=True)
        except Exception as e:
            print(f"[ws-gg] inst{i}: inference error {e}", flush=True)
            continue
        if grasps is None or len(grasps) == 0:
            print(f"[ws-gg] inst{i}: 0 grasps", flush=True)
            continue
        grasps = grasps.cpu().numpy().astype(np.float32)
        conf = conf.cpu().numpy().astype(np.float32)
        grasps[:, :3, 3] += mean                          # un-center → robot-local
        grasps[:, 3, 3] = 1.0
        out[f"inst{i}_grasps"] = grasps
        out[f"inst{i}_conf"] = conf
        print(f"[ws-gg] inst{i}: {len(grasps)} grasps conf[{conf.min():.2f},{conf.max():.2f}]", flush=True)

    out["n_inst"] = np.array([n])
    np.savez_compressed(args.out_npz, **out)
    print(f"[ws-gg] wrote {args.out_npz}", flush=True)


if __name__ == "__main__":
    main()

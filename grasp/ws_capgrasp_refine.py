"""Runs on WORKSTATION (graspgen env). CapGrasp WITH the 20-step constrained refinement the ZMQ
server skips (RefineNN.improve_grasps_sampling_based_constrained). Sample -> refine -> score, per
SAM instance, top-down cone, REAL cloud. Pushes grasps up the evaluator -> cleaner/higher-score.

Checkpoint root defaults to ~/CAPGrasp/checkpoints_2d/checkpoints_2d; override with
PERCEPTION_CAPGRASP_CKPT (set by the orchestrator from config.yaml).
"""
import argparse
import os
import sys

CAPGRASP_DIR = os.path.expanduser("~/CAPGrasp")
sys.path.insert(0, CAPGRASP_DIR)
import numpy as np
from grasp_sampler_refiner import Validator, load_network_from_file
from utils.refine import RefineNN
from utils.utils import convert_qt_to_transformation_matrix

CKPT_BASE = os.environ.get("PERCEPTION_CAPGRASP_CKPT",
    os.path.join(CAPGRASP_DIR, "checkpoints_2d/checkpoints_2d"))
VAE_DIR = os.path.join(CKPT_BASE,
    "vae_lr_0002_bs_300_scale_1_npoints_128_radius_02_latent_size_4_position_constrained"
    "_orientation_constrained_continuous_equivariant_clusters_prerendered_continuous_equi_regloss")
EVAL_DIR = os.path.join(CKPT_BASE,
    "evaluator_lr_0002_bs_200_scale_1_npoints_128_radius_02pointnet++_clusters_prerendered_0401")


def to_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--num-grasps", type=int, default=200)
    ap.add_argument("--half-angle", type=float, default=20.0)
    ap.add_argument("--refine-steps", type=int, default=20)
    args = ap.parse_args()

    sampler = load_network_from_file(VAE_DIR, gpu_ids=0, checkpoints_dir=CKPT_BASE, num_grasps_per_object=10)
    evaluator = load_network_from_file(EVAL_DIR, gpu_ids=0, checkpoints_dir=CKPT_BASE, evaluate=True, num_grasps_per_object=10)
    validator = Validator(sampler, evaluator, batch_max_size=args.num_grasps)
    refiner = RefineNN(evaluator)
    cone = np.array([0.0, 0.0, -1.0])

    d = np.load(args.in_npz, allow_pickle=True)
    n = int(d["n_inst"][0])
    out = {}
    for i in range(n):
        pc = np.asarray(d[f"inst{i}_pc"], np.float64)
        if len(pc) < 20:
            print(f"[refine] inst{i}: {len(pc)} pts skip", flush=True); continue
        mean = pc.mean(0)
        pcn = (pc - mean)
        idx = np.random.choice(len(pcn), 1024, replace=len(pcn) < 1024)
        pcn = pcn[idx].astype(np.float32)

        qt, sc0 = validator.forward(pcn, num_grasps=args.num_grasps,
                                    approach_direction=cone, approach_angle=args.half_angle, angmode="degree")
        qt = to_np(qt).astype(np.float32)
        sc0 = to_np(sc0).reshape(-1)
        imp_qt, imp_succ = refiner.improve_grasps_sampling_based_constrained(
            pcn, qt, cone, args.half_angle, num_refine_steps=args.refine_steps)
        imp_qt = to_np(imp_qt).astype(np.float32)
        imp_succ = to_np(imp_succ).reshape(-1)

        g4 = convert_qt_to_transformation_matrix(imp_qt, numpy=True).astype(np.float32)
        g4[:, :3, 3] += mean.astype(np.float32)
        g4[:, 3, 3] = 1.0
        out[f"inst{i}_grasps"] = g4
        out[f"inst{i}_conf"] = imp_succ.astype(np.float32)
        print(f"[refine] inst{i}: {len(g4)} grasps  score before med={np.median(sc0):.2f} "
              f"after med={np.median(imp_succ):.2f} max={imp_succ.max():.2f}  >=0.5:{(imp_succ>=0.5).mean()*100:.0f}%", flush=True)

    out["n_inst"] = np.array([n])
    np.savez_compressed(args.out_npz, **out)
    print(f"[refine] wrote {args.out_npz}", flush=True)


if __name__ == "__main__":
    main()

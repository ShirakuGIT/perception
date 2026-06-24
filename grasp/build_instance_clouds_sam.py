"""Stage 1 (SAM identity source). Crop the scene cloud by SAM3 2D masks.

Each kept mask = one stable instance id (and its SAM text prompt = a tentative name). Mask is
in the RGB frame -> applied to the color-aligned raw depth (depth_m.npy) and backprojected to
robot-local. Dedup overlapping masks (IoU) and drop masks whose backprojected centroid falls
outside the table workspace (kills robot base / background clutter).

Out: <cap>/instance_clouds.npz + instance_names.json + keep_order.json (mask indices in
instance-id order, consumed by the CLIP naming step).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from capture_io import backproject_mask, load_capture

from perception.config import load_config

WORKSPACE_HELP = "xmin,ymin,zmin,xmax,ymax,zmax (default: from config.yaml)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", required=True)
    ap.add_argument("--masks", default="sam3_generic.npz")
    ap.add_argument("--iou-dedup", type=float, default=0.4)
    ap.add_argument("--handeye", default=None, help="handeye_result.json path (default: config)")
    ap.add_argument("--workspace", default=None, help=WORKSPACE_HELP)
    args = ap.parse_args()
    cap = Path(args.cap)

    cfg = load_config()
    handeye = args.handeye or cfg.paths.handeye
    workspace = tuple(float(v) for v in args.workspace.split(",")) if args.workspace else cfg.workspace

    md = np.load(cap / args.masks, allow_object=True)
    names, M, sc = list(md["names"]), md["masks"], md["scores"]
    # raw depth = color-aligned (SAM mask is in RGB frame); FS depth is IR-frame -> would misalign
    depth, rgb, K, T = load_capture(cap, handeye, prefer_fs=False)

    order = np.argsort(-sc)
    kept, out, manifest = [], {}, []
    for i in order:
        w, (px, py) = backproject_mask(M[i], depth, K, T)
        if len(w) < 50:
            continue
        c = np.median(w, 0)
        if not (workspace[0] < c[0] < workspace[3] and workspace[1] < c[1] < workspace[4]
                and workspace[2] < c[2] < workspace[5]):
            continue
        # IoU dedup vs already-kept masks
        is_dup = False
        for j in kept:
            a = M[i] > 0; b = M[j] > 0
            if (a & b).sum() / max((a | b).sum(), 1) > args.iou_dedup:
                is_dup = True; break
        if is_dup:
            continue
        idx = len(kept)
        # workspace-clip the instance points too (mask edges can catch table/neighbor)
        m = np.all(w > np.array(workspace[:3]), 1) & np.all(w < np.array(workspace[3:]), 1)
        pc = w[m].astype(np.float32)
        col = rgb[py[m], px[m]].astype(np.uint8)
        out[f"inst{idx}_pc"] = pc
        out[f"inst{idx}_col"] = col
        manifest.append((idx, str(names[i]), float(sc[i]), len(pc),
                         float(c[0]), float(c[1]), float(c[2])))
        kept.append(i)
        print(f"  inst{idx}: '{names[i]}' score={sc[i]:.2f} pts={len(pc)} local=({c[0]:.2f},{c[1]:.2f},{c[2]:.2f})")

    out["n_inst"] = np.array([len(kept)])
    np.savez_compressed(cap / "instance_clouds.npz", **out)
    (cap / "instance_names.json").write_text(json.dumps(
        [{"id": m[0], "name": m[1], "score": m[2]} for m in manifest], indent=2))
    # kept mask indices in instance-id order — CLIP naming crops the same masks in this order
    (cap / "keep_order.json").write_text(json.dumps([int(k) for k in kept]))
    print(f"[sam-crop] {len(kept)} instances → {cap/'instance_clouds.npz'} (+ instance_names.json, keep_order.json)")


if __name__ == "__main__":
    main()

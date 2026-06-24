"""Runs on WORKSTATION (sam3 env). Recognition step: name each SAM instance via CLIP, bound by
JOINT 1:1 assignment over the KNOWN closed object set. Reliability comes from the constraint
(each known object present exactly once) + Hungarian assignment, not per-crop argmax — so similar
boxes can't steal each other's slot. Identity (mask id) stays fixed; this only attaches names.

In:  rgb.png, generic masks npz (names=generic prompt, masks KxHxW), known-names json.
Out: id->name json [{id, name, clip_score}], extras (more instances than names) left "unknown".
"""
import argparse
import json

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from transformers import CLIPModel, CLIPProcessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--masks", required=True, help="generic masks npz (masks KxHxW)")
    ap.add_argument("--names-json", required=True, help="known closed-set object names")
    ap.add_argument("--keep-order-json", required=True, help="kept instance order: list of mask indices")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--pad", type=int, default=12)
    ap.add_argument("--reject", type=float, default=0.18, help="min CLIP sim to accept a name")
    args = ap.parse_args()

    names = json.load(open(args.names_json))
    keep = json.load(open(args.keep_order_json))           # mask indices, in instance-id order
    md = np.load(args.masks, allow_pickle=True)
    M = md["masks"]
    rgb = Image.open(args.rgb).convert("RGB")
    W, H = rgb.size

    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").cuda().eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    # crops per kept instance (bbox of mask + pad)
    crops = []
    for mi in keep:
        ys, xs = np.where(M[mi] > 0)
        x0, x1 = max(0, xs.min() - args.pad), min(W, xs.max() + args.pad)
        y0, y1 = max(0, ys.min() - args.pad), min(H, ys.max() + args.pad)
        crops.append(rgb.crop((x0, y0, x1, y1)))

    with torch.no_grad():
        inp = proc(text=names, images=crops, return_tensors="pt", padding=True).to("cuda")
        out = model(**inp)
        # logits_per_image = (n_inst, n_names) similarity (already CLIP-scaled). Version-robust.
        sim = out.logits_per_image.cpu().numpy()

    # Hungarian: maximize total similarity → 1:1. More instances than names → extras unassigned.
    row, col = linear_sum_assignment(-sim)
    assigned = {int(r): int(c) for r, c in zip(row, col)}
    out = []
    for inst_id in range(len(keep)):
        if inst_id in assigned:
            c = assigned[inst_id]; s = float(sim[inst_id, c])
            name = names[c] if s >= args.reject else "unknown"
        else:
            name = "unknown"; s = float(sim[inst_id].max())
        out.append({"id": inst_id, "name": name, "clip_score": round(s, 3)})
        print(f"[clip] inst{inst_id} -> {name} (sim={s:.3f})", flush=True)
    json.dump(out, open(args.out_json, "w"), indent=2)
    print(f"[clip] wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

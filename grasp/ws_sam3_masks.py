"""Runs on WORKSTATION via ssh-exec. SAM3 text-prompted instance segmentation = the SINGLE
IDENTITY source. Each text prompt is the object NAME; SAM3 returns its mask(s). Identity + name
assigned ONCE here, propagated downstream (crop→GraspGen) → no re-association anywhere.

Out: npz with names[] (one row per accepted mask), masks (K,H,W) uint8, scores (K,).
"""
import argparse
import json

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--prompts-json", required=True, help="JSON list of text prompts (= names)")
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--keep-all", action="store_true", help="keep all masks per prompt (generic prompts), not just best")
    ap.add_argument("--min-px", type=int, default=300)
    args = ap.parse_args()

    prompts = json.load(open(args.prompts_json))
    image = Image.open(args.rgb).convert("RGB")
    W, H = image.size
    model = Sam3Model.from_pretrained("facebook/sam3", device_map="cuda")
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    img_inputs = processor(images=image, return_tensors="pt").to(model.device)
    with torch.no_grad():
        vis = model.get_vision_features(pixel_values=img_inputs.pixel_values)

    names, masks, scores = [], [], []
    for prompt in prompts:
        ti = processor(text=prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(vision_embeds=vis, **ti)
        res = processor.post_process_instance_segmentation(
            out, threshold=args.threshold, mask_threshold=0.5,
            target_sizes=[(H, W)])[0]
        if len(res["masks"]) == 0:
            print(f"[sam3] '{prompt}': no objects", flush=True)
            continue
        order = list(range(len(res["masks"]))) if args.keep_all else [int(np.argmax([float(s) for s in res["scores"]]))]
        kept = 0
        for bi in order:
            m = res["masks"][bi].cpu()
            m = (m > 0.5).numpy().astype(np.uint8) if m.dtype != torch.bool else m.numpy().astype(np.uint8)
            if int(m.sum()) < args.min_px:
                continue
            names.append(prompt); masks.append(m); scores.append(float(res["scores"][bi])); kept += 1
        print(f"[sam3] '{prompt}': {len(res['masks'])} found, kept {kept}", flush=True)

    if not masks:
        print("[sam3] NO masks at all", flush=True)
        np.savez_compressed(args.out_npz, names=np.array([], dtype=object), scores=np.array([]))
        return
    np.savez_compressed(args.out_npz, names=np.array(names, dtype=object),
                        masks=np.stack(masks).astype(np.uint8), scores=np.array(scores))
    print(f"[sam3] wrote {args.out_npz}: {len(names)} named masks", flush=True)


if __name__ == "__main__":
    main()

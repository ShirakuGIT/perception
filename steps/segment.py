"""segment.py — SAM3 segmentation step. Run inside 'sam3' conda env.

Wraps make_mask.py logic with CLI args so the pipeline server can call it
with per-experiment paths. Original make_mask.py is NOT modified.

Usage:
    conda run -n sam3 python segment.py \
        --rgb     /path/to/rgb.png \
        --seg-dir /path/to/seg/ \
        --prompts /path/to/prompts.json

prompts.json supports two formats:
    [["deodorant spray can", "slug"], ...]           -- original
    [["axe body spray", "slug", ["spray can", "aerosol can"]], ...] -- with fallbacks

When original prompt scores < THRESHOLD, fallbacks are tried in order;
best-scoring mask across all attempts is used.

Output per prompt:
    {seg_dir}/mask_{slug}.png   — binary mask (uint8, 0/255), top scoring
    {seg_dir}/crop_{slug}.png   — cropped RGB region
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

THRESHOLD = 0.5  # primary threshold
FALLBACK_THRESHOLD = 0.35  # lower bar for fallback prompts

# Generic shape-based fallbacks tried when original prompt scores < THRESHOLD.
# Primary prompt should use color+shape ("black spray can").
# Brand names score poorly in SAM3 (not in training distribution).
# Explicit per-prompt fallbacks can be passed as 3rd element in prompts.json:
#   ["axe body spray", "axe_body_spray", ["black spray can"]]
SHAPE_FALLBACKS = [
    "spray can",
    "deodorant spray can",
    "aerosol can",
    "bottle",
    "cardboard box",
    "rectangular box",
    "cylindrical container",
    "plastic bottle",
    "can",
    "container",
]


def _run_prompt(model, processor, vision_embeds, prompt_text, orig_h, orig_w,
                threshold: float):
    """Return (mask_np, bbox, score) or None if below threshold."""
    text_inputs = processor(text=prompt_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(vision_embeds=vision_embeds, **text_inputs)

    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=0.5,
        target_sizes=[(orig_h, orig_w)],
    )[0]

    if len(results["masks"]) == 0:
        return None

    scores = results["scores"]
    best   = int(scores.argmax())
    score  = float(scores[best])
    mask_t = results["masks"][best].cpu()
    bbox   = results["boxes"][best].cpu().tolist()
    mask_np = (mask_t > 0.5).numpy() if mask_t.dtype != torch.bool else mask_t.numpy()
    return mask_np, bbox, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb",      required=True)
    ap.add_argument("--seg-dir",  required=True)
    ap.add_argument("--prompts",  required=True,
                    help="JSON file: [[prompt_text, slug] or [prompt_text, slug, [fallbacks]]]")
    args = ap.parse_args()

    seg_dir = Path(args.seg_dir)
    seg_dir.mkdir(parents=True, exist_ok=True)

    raw_pairs = json.loads(Path(args.prompts).read_text())

    print("[SAM3] loading model...")
    model     = Sam3Model.from_pretrained("facebook/sam3", device_map="cuda")
    processor = Sam3Processor.from_pretrained("facebook/sam3")

    image   = Image.open(args.rgb).convert("RGB")
    orig_w, orig_h = image.size
    print(f"[SAM3] image {orig_w}x{orig_h}")

    img_inputs = processor(images=image, return_tensors="pt").to(model.device)
    with torch.no_grad():
        vision_embeds = model.get_vision_features(pixel_values=img_inputs.pixel_values)

    for entry in raw_pairs:
        prompt_text = entry[0]
        slug        = entry[1]
        # Optional explicit fallback list as third element — appended before SHAPE_FALLBACKS
        explicit_fallbacks = entry[2] if len(entry) > 2 else []

        print(f"[SAM3] '{prompt_text}' → slug='{slug}'")

        # Try original prompt at full threshold
        result = _run_prompt(model, processor, vision_embeds,
                             prompt_text, orig_h, orig_w, THRESHOLD)
        used_prompt = prompt_text

        if result is None:
            print(f"[SAM3]   original prompt below threshold={THRESHOLD} — trying fallbacks")

            # Try original at lower threshold first (might work for near-miss cases)
            result_low = _run_prompt(model, processor, vision_embeds,
                                     prompt_text, orig_h, orig_w, FALLBACK_THRESHOLD)

            # Try all fallbacks at FALLBACK_THRESHOLD, collect best
            best_score = result_low[2] if result_low else -1.0
            best_result = result_low
            best_fb = prompt_text if result_low else None

            for fb in (explicit_fallbacks + SHAPE_FALLBACKS):
                r = _run_prompt(model, processor, vision_embeds,
                                fb, orig_h, orig_w, FALLBACK_THRESHOLD)
                if r is not None and r[2] > best_score:
                    best_score = r[2]
                    best_result = r
                    best_fb = fb

            if best_result is None:
                print(f"[SAM3] WARNING: no mask found for '{prompt_text}' or any fallback")
                continue

            result = best_result
            used_prompt = best_fb
            print(f"[SAM3]   fallback used: '{used_prompt}'  score={result[2]:.3f}")

        mask_np, bbox, score = result

        mask_img = Image.fromarray(mask_np.astype(np.uint8) * 255)
        mask_img.save(seg_dir / f"mask_{slug}.png")

        image.crop(bbox).save(seg_dir / f"crop_{slug}.png")

        print(f"[SAM3]   score={score:.3f}  pixels={int(mask_np.sum())}  "
              f"prompt='{used_prompt}'  → mask_{slug}.png")


if __name__ == "__main__":
    main()

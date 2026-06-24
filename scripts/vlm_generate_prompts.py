#!/usr/bin/env python3
"""vlm_generate_prompts.py — Use a Vision-Language Model to auto-generate object prompts.

Looks at the RGB image and produces the `prompts`, `known_names`, and `generic_prompts` fields
that the pipeline normally reads from `scene.yaml`. This replaces manual scene editing.

Backends (set with --backend):
  ollama (default):  Local LLaVA/Moondream via Ollama (requires `ollama pull llava`).
                     Fast, private, no API key. Best for everyday use.
  openai:            GPT-4o / GPT-4V (requires $OPENAI_API_KEY). Best quality.
  hf:                HuggingFace transformers (requires GPU, e.g. Qwen2-VL).
                     Falls under the `sam3` conda env (has transformers).

Usage:
  # Generate prompts from an image and save as scene.yaml
  python scripts/vlm_generate_prompts.py --rgb captures/exp01/rgb.png --out scene.yaml

  # Or pipe directly into run_pipeline.py
  python scripts/vlm_generate_prompts.py --rgb inputs/rgb.png --out /dev/stdout \\
    | python run_pipeline.py --rgb inputs/rgb.png --cam-K cam_K.json --prompts -

Output format:
  {
    "prompts": [
      {"name": "black spray can", "fallbacks": ["spray can", "aerosol can"]},
      {"name": "red cracker box", "fallbacks": ["cardboard box", "rectangular box"]}
    ],
    "known_names": ["black spray can", "red cracker box", ...],
    "generic_prompts": ["box", "can", "bottle"]
  }
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

try:
    import ollama
except ImportError:
    ollama = None

try:
    import openai as _openai
except ImportError:
    _openai = None


# System prompt for the VLM — instructs it to list visible objects.
_SYSTEM_PROMPT = """You are a robotics perception assistant. Your task is to list every visible 
graspable object on the table in this image. For each object, produce:
1) A short descriptive name (color + shape/type, no brand names — e.g. "black spray can" not "Axe")
2) 1–3 fallback descriptions (shorter aliases)

Output ONLY valid JSON with this exact structure. No markdown, no explanation:
{
  "objects": [
    {"name": "black spray can", "fallbacks": ["spray can", "aerosol can"]},
    {"name": "red cracker box", "fallbacks": ["red box", "cardboard box"]}
  ]
}

Rules:
- Use color + shape: "black spray can", "red cracker box", "blue cleaner bottle"
- NEVER use brand names or product names
- If two objects look similar, distinguish them by secondary features or position
- Include all objects that a robot could grasp
- At least 3 objects, at most 15
- Each name should be 2–5 words, concise"""


def _ollama_generate(rgb_path: str, model: str = "llava") -> list[dict]:
    """Query Ollama with a local vision model (LLaVA, Moondream, etc.)."""
    if ollama is None:
        raise RuntimeError("ollama not installed — pip install ollama")
    import base64
    with open(rgb_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()
    resp = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": _SYSTEM_PROMPT,
                   "images": [img_b64]}],
        format="json",
    )
    text = resp["message"]["content"]
    return _parse_json(text)


def _openai_generate(rgb_path: str, model: str = "gpt-4o") -> list[dict]:
    """Query OpenAI GPT-4o / GPT-4V."""
    if _openai is None:
        raise RuntimeError("openai not installed — pip install openai")
    import base64
    client = _openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    with open(rgb_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": _SYSTEM_PROMPT},
            {"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{img_b64}"}},
        ]}],
        response_format={"type": "json_object"},
    )
    text = resp.choices[0].message.content
    return _parse_json(text)


def _hf_generate(rgb_path: str, model: str = "Qwen/Qwen2-VL-7B-Instruct") -> list[dict]:
    """HuggingFace transformers — runs on GPU. Use from the 'sam3' conda env."""
    import torch
    from PIL import Image
    from transformers import AutoModelForPreTraining, AutoProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[vlm] loading {model} on {device} ...", file=sys.stderr)
    processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
    model_hf = AutoModelForPreTraining.from_pretrained(
        model, trust_remote_code=True, torch_dtype=torch.float16).to(device)
    image = Image.open(rgb_path).convert("RGB")
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": _SYSTEM_PROMPT},
        ]}
    ]
    prompt = processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model_hf.generate(**inputs, max_new_tokens=512)
    text = processor.decode(out[0], skip_special_tokens=True)
    return _parse_json(text, strip_prompt=True)


def _parse_json(text: str, strip_prompt: bool = False) -> list[dict]:
    """Parse JSON from VLM response. Handles markdown ```json fences."""
    text = text.strip()
    if strip_prompt:
        # Hf sometimes prepends the prompt — take only the JSON part
        idx = text.find("{")
        text = text[idx:] if idx >= 0 else text
    # Remove ```json ... ``` fences
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
    data = json.loads(text)
    if isinstance(data, list):
        return [{"name": o["name"], "fallbacks": o.get("fallbacks", [])} for o in data]
    if "objects" in data:
        return [{"name": o["name"], "fallbacks": o.get("fallbacks", [])}
                for o in data["objects"]]
    raise ValueError(f"Unexpected JSON structure: {json.dumps(data, indent=2)[:200]}")


def main():
    ap = argparse.ArgumentParser(
        description="Auto-generate object prompts from an RGB image using a VLM")
    ap.add_argument("--rgb", required=True, help="Path to RGB PNG image")
    ap.add_argument("--out", default="/dev/stdout",
                    help="Output path (default: stdout). Use .yaml extension for direct scene.yaml.")
    ap.add_argument("--backend", choices=["ollama", "openai", "hf"],
                    default="ollama", help="VLM backend")
    ap.add_argument("--model",
                    help="Model name (default: llava for ollama, gpt-4o for openai, "
                         "Qwen/Qwen2-VL-7B-Instruct for hf)")
    args = ap.parse_args()

    if not Path(args.rgb).exists():
        print(f"ERROR: {args.rgb} not found", file=sys.stderr)
        sys.exit(1)

    # Set default models per backend
    models = {"ollama": "llava", "openai": "gpt-4o", "hf": "Qwen/Qwen2-VL-7B-Instruct"}
    model = args.model or models[args.backend]

    # Generate
    print(f"[vlm] backend={args.backend} model={model}", file=sys.stderr)
    gens = {"ollama": _ollama_generate, "openai": _openai_generate, "hf": _hf_generate}
    objects = gens[args.backend](args.rgb, model)

    # Build scene.yaml-compatible output
    names = [o["name"] for o in objects]
    output = {
        "prompts": objects,
        "known_names": names,
        "generic_prompts": ["box", "can", "bottle"],
    }
    text = json.dumps(output, indent=2)

    out_path = args.out if args.out != "/dev/stdout" else None
    if out_path:
        Path(out_path).write_text(text)
        print(f"[vlm] wrote {len(objects)} objects → {out_path}", file=sys.stderr)
    else:
        print(text)

    print(f"[vlm] done — {len(objects)} objects detected", file=sys.stderr)


if __name__ == "__main__":
    main()

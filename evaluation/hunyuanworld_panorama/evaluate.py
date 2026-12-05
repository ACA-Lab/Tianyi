"""Score the archived HunyuanWorld-1 text-to-panorama prompt with CLIP."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

CONFIG = (
    Path(__file__).resolve().parents[2]
    / "tianyi/models/hunyuanworld_panorama/config.json"
)

CLIP = "openai/clip-vit-large-patch14"
REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("/outputs/panorama.png"))
    parser.add_argument("--output", type=Path, default=Path("/outputs/clip_score.json"))
    args = parser.parse_args()
    prompt = json.loads(CONFIG.read_text())["prompt"]

    model = CLIPModel.from_pretrained(
        CLIP, revision=REVISION, use_safetensors=True
    ).eval()
    processor = CLIPProcessor.from_pretrained(CLIP, revision=REVISION, use_fast=False)
    with Image.open(args.image) as image, torch.inference_mode():
        text = processor(text=[prompt], return_tensors="pt", padding=True)
        pixels = processor(images=image.convert("RGB"), return_tensors="pt")
        text_features = model.get_text_features(**text)
        image_features = model.get_image_features(**pixels)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        value = (image_features @ text_features.T).item()

    result = {"metric": "CLIP-T cosine", "samples": 1, "prompt": prompt, "score": value}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

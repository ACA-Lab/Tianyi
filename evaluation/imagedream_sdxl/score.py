"""Score the four generated views per input with CLIP image cosine similarity."""

import argparse
import json
import math
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path("/outputs")


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


@torch.inference_mode()
def score(root, *, composited=False, device="cuda"):
    checkpoint = snapshot_download(
        repo_id="openai/clip-vit-large-patch14",
        revision="32bd64288804d66eefd0ccbe215aa642df71cc41",
        allow_patterns=["*.json", "merges.txt", "model.safetensors"],
    )
    model = (
        CLIPModel.from_pretrained(checkpoint, local_files_only=True).eval().to(device)
    )
    processor = CLIPProcessor.from_pretrained(checkpoint, local_files_only=True)
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    results = []
    for position, case in enumerate(fixtures["cases"]):
        views = root / "views" / f"{position:02d}"
        reference = (
            views / "condition.png"
            if composited
            else root / "inputs" / f"{position:02d}.png"
        )
        images = [rgb(reference)]
        images.extend(rgb(views / f"{view:02d}.png") for view in range(4))
        batch = processor(images=images, return_tensors="pt").to(device)
        features = model.get_image_features(**batch)
        features = torch.nn.functional.normalize(features.float(), dim=-1)
        values = (features[1:] @ features[0]).cpu().tolist()
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Invalid CLIP cosine for {case['member']}")
        results.append(
            {
                "image": case["member"],
                "view_cosines": values,
                "mean": sum(values) / len(values),
            }
        )
    metrics = {
        "mean_clip_cosine": sum(row["mean"] for row in results) / len(results),
        "samples": results,
    }
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--composited",
        action="store_true",
        help="Score against the saved RGB condition",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    score(ROOT, composited=args.composited, device=args.device)

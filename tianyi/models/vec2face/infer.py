"""Generate a 112 × 112 portrait from a random Vec2Face identity embedding."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from pixel_generator.vec2face.model_vec2face import vec2face_vit_base_patch16


def load_model():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = vec2face_vit_base_patch16(**config["model_args"]).cuda()
    weights = hf_hub_download(**config["checkpoint"])
    state = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_vec2face"])
    return model.eval()


@torch.inference_mode()
def generate(model, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    embedding = torch.randn(1, 512, device="cuda")
    embedding = embedding / embedding.norm(dim=1, keepdim=True) * 20
    _, _, image, _, _ = model(embedding)
    rgb = image[0].float().cpu().permute(1, 2, 0).numpy()
    return Image.fromarray(((rgb + 1) / 2 * 255).clip(0, 255).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model()
    for position in range(args.count):
        generate(model, args.seed + position).save(
            args.output_dir / f"{position:04d}.png"
        )


if __name__ == "__main__":
    main()

"""Generate unconditional 128 × 128 dog images with LaikaDream v1."""

import argparse
import runpy
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "laikastudio/laikadream-v1"
REVISION = "9716a4fc4b3b02e1b7f7616ec43c0bbdf5836e6c"


def load_model():
    source = hf_hub_download(REPO, "generator.py", revision=REVISION)
    checkpoint = hf_hub_download(REPO, "model.pth", revision=REVISION)
    model = runpy.run_path(source)["Generator128"]()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.cuda().eval()


@torch.inference_mode()
def generate(model, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    noise = torch.randn(1, 100, 1, 1, device="cuda", generator=rng)
    image = model(noise)[0]
    pixels = ((image.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0)
    return Image.fromarray(pixels.cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    model = load_model()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for position in range(args.count):
        generate(model, args.seed + position).save(
            args.output_dir / f"{position:04d}.png"
        )


if __name__ == "__main__":
    main()

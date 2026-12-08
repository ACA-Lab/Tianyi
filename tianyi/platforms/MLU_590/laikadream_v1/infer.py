"""Generate 128 × 128 dog images using LaikaDream v1 on MLU590."""

import argparse
import json
from pathlib import Path

import torch
from generator import Generator128
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_precision()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    path = hf_hub_download(**config["checkpoint"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Generator128()
    model.load_state_dict(state)
    model.to("mlu:0").eval()
    with torch.inference_mode():
        for position in range(args.count):
            torch.manual_seed(args.seed + position)
            noise = torch.randn(1, 100, 1, 1, device="mlu:0")
            output = model(noise)[0]
            pixels = ((output.clamp(-1, 1) + 1) * 127.5).byte()
            image = Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())
            image.save(args.output_dir / f"{position:04d}.png")


if __name__ == "__main__":
    main()

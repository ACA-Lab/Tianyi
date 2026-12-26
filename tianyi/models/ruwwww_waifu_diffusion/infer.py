"""Generate unconditional anime faces with the author's rectified-flow JiT."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from waifu_jit import JiTInference


def main(*, device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())

    torch.set_num_threads(4)
    checkpoint = hf_hub_download(**config["checkpoint"])
    generator = JiTInference(checkpoint, torch.device(device))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        rgb = generator.generate(
            steps=config["num_inference_steps"], seed=args.seed + index
        )
        Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(
            args.output_dir / f"{index:04d}.png"
        )


if __name__ == "__main__":
    main()

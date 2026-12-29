"""Generate a mesh from an RGBA image and a normalized bounding box."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from hy3dshape.pipelines import Hunyuan3DOmniSiTFlowMatchingPipeline


def reconstruct(image, bbox, output, seed=42, *, device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = snapshot_download(**config["checkpoint"])
    dino = snapshot_download(**config["image_encoder"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    pipeline = Hunyuan3DOmniSiTFlowMatchingPipeline.from_pretrained(
        model, dino_path=dino, device=device, dtype=torch.float16
    )
    with torch.inference_mode():
        shape = pipeline(
            image=str(image),
            bbox=torch.as_tensor(bbox, device=device, dtype=torch.float16).reshape(
                1, 1, 3
            ),
            generator=torch.Generator(device=device).manual_seed(seed),
            **config["sampling"],
        )["shapes"][0][0]
    output.parent.mkdir(parents=True, exist_ok=True)
    shape.export(output)


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--bbox", type=float, nargs=3, metavar=("X", "Y", "Z"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    reconstruct(args.image, args.bbox, args.output, args.seed, device=device)


if __name__ == "__main__":
    main()

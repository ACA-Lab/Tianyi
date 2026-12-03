"""Generate the six RGB and depth faces of a cubemap from a front RGB-D view."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from app import build_pipeline, inference
from huggingface_hub import snapshot_download
from PIL import Image


def load_model():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    return build_pipeline(
        snapshot_download(**config["checkpoint"]),
        device=torch.device("cuda"),
        local_files_only=True,
    )


def generate(pipe, front, depth, prompts):
    generator = torch.Generator(device="cuda").manual_seed(42)
    with torch.inference_mode(), torch.autocast("cuda"):
        output = inference(
            pipe,
            Image.fromarray(front),
            Image.fromarray(depth),
            prompts,
            height=512,
            width=512,
            output_type="np",
            num_inference_steps=50,
            guidance_scale=7.5,
            normalize_scale=0.6,
            generator=generator,
        )
    return output["images"][0], np.asarray(output["depths"][0], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", required=True, type=Path)
    parser.add_argument(
        "--depth",
        required=True,
        type=Path,
        help="Front radial depth in meters, stored as a float32 EXR.",
    )
    parser.add_argument(
        "--prompts",
        required=True,
        type=Path,
        help="One prompt per line in front, right, back, left, up, down order.",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prompts = args.prompts.read_text().splitlines()
    if len(prompts) != 6:
        parser.error("--prompts must have six lines")
    with Image.open(args.front) as image:
        front = np.asarray(image.convert("RGB"))
    depth = cv2.imread(str(args.depth), cv2.IMREAD_UNCHANGED)
    rgb, z_depth = generate(load_model(), front, depth, prompts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, rgb=rgb, z_depth=z_depth)


if __name__ == "__main__":
    main()

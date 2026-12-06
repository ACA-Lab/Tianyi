"""Caption a single image or a JSONL batch using the same loaded model."""

import argparse
import json
import random
from pathlib import Path


def read_requests(description):
    parser = argparse.ArgumentParser(description=description)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--image", type=Path)
    input_group.add_argument("--requests", type=Path)
    parser.add_argument(
        "--prompt",
        default="Describe the image in one concise sentence. Do not include analysis.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        return [json.loads(line) for line in args.requests.read_text().splitlines()]
    if not args.output:
        parser.error("--image requires --output")
    return [vars(args)]


def write_caption(output, text):
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text.strip() + "\n")


def run_cli(load, config_file, description, *, seed_device=None):
    import numpy as np
    import torch
    from PIL import Image

    requests = read_requests(description)
    caption = load(json.loads(config_file.read_text()))
    if seed_device is None:
        seed_device = torch.cuda.manual_seed_all
    with torch.inference_mode():
        for request in requests:
            seed = request["seed"]
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            seed_device(seed)
            path = Path(request["image"]).resolve()
            with Image.open(path) as image:
                text = caption(image.convert("RGB"), path, request["prompt"])
            write_caption(request["output"], text)

"""Predict scene geometry and camera poses with Pi3."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file


def load_model(model, repo_id, revision, device="cuda:0"):
    checkpoint = hf_hub_download(repo_id, "model.safetensors", revision=revision)
    model.load_state_dict(load_file(checkpoint), strict=True)
    return model.eval().to(device)


def load_images(paths):
    images = []
    for path in paths:
        with Image.open(path) as source:
            images.append(source.convert("RGB"))
    width, height = images[0].size
    scale = math.sqrt(255000 / (width * height))
    width, height = width * scale, height * scale
    cols, rows = round(width / 14), round(height / 14)
    while cols * rows * 196 > 255000:
        if cols / rows > width / height:
            cols -= 1
        else:
            rows -= 1
    size = (max(1, cols) * 14, max(1, rows) * 14)
    return torch.stack(
        [
            torch.from_numpy(
                np.asarray(
                    image.resize(size, Image.Resampling.LANCZOS), dtype=np.float32
                ).transpose(2, 0, 1)
            )
            / 255
            for image in images
        ]
    )


def run_requests(predict, requests, device="cuda:0"):
    device = torch.device(device)
    for request in requests:
        images = load_images(request["images"]).unsqueeze(0).to(device)
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16):
            result = predict(images)
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            **{
                key: result[key].float().cpu().numpy()
                for key in ("points", "local_points", "conf", "camera_poses")
            },
        )


def read_requests(description):
    parser = argparse.ArgumentParser(description=description)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--images", nargs="+", type=Path)
    group.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        return json.loads(args.requests.read_text())
    if args.output is None:
        parser.error("--images requires --output")
    return [{"images": args.images, "output": args.output}]


def main(device="cuda:0"):
    from pi3.models.pi3 import Pi3

    requests = read_requests(__doc__)
    model = load_model(
        Pi3(), "yyfz233/Pi3", "ae722e7039287d0c8fde9f11f197f804f44b510c", device
    )
    run_requests(model, requests, device)


if __name__ == "__main__":
    main()

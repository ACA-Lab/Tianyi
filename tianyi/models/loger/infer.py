"""Reconstruct camera geometry from successive RGB frames with LoGeR."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from huggingface_hub import snapshot_download
from loger.models.pi3 import Pi3
from PIL import Image
from torchvision.transforms.functional import to_tensor


def load_model(*, device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    source = (
        Path(
            snapshot_download(
                **config["checkpoint"],
                allow_patterns=["LoGeR/latest.pt", "LoGeR/original_config.yaml"],
            )
        )
        / "LoGeR"
    )
    model = Pi3(
        **yaml.safe_load((source / "original_config.yaml").read_text())["model"]
    )
    checkpoint = torch.load(
        source / "latest.pt", map_location="cpu", weights_only=False
    )
    state = checkpoint.get("model_state_dict", checkpoint)
    weights = {
        name[7:] if name.startswith("module.") else name: value
        for name, value in state.items()
    }
    model.load_state_dict(weights, strict=True)
    return model.eval().to(device), config["inference"]


def image_batch(paths):
    with Image.open(paths[0]) as first:
        width, height = first.size
    scale = math.sqrt(255000 / (width * height))
    columns, rows = round(width * scale / 14), round(height * scale / 14)
    while columns * rows * 14**2 > 255000:
        if columns / rows > width / height:
            columns -= 1
        else:
            rows -= 1
    size = max(1, columns) * 14, max(1, rows) * 14
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(
                to_tensor(image.convert("RGB").resize(size, Image.Resampling.LANCZOS))
            )
    return torch.stack(frames)[None]


@torch.no_grad()
def infer_scene(model_context, paths, *, device="cuda"):
    model, options = model_context
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        predictions = model(image_batch(paths).to(device), **options)
    return {
        name: value.float().cpu().numpy()
        for name, value in predictions.items()
        if torch.is_tensor(value)
    }


def depth_maps(arrays):
    return arrays["local_points"][0, ..., 2]


def main(loader=load_model, predict=infer_scene):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arrays = predict(loader(), args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)


if __name__ == "__main__":
    main()

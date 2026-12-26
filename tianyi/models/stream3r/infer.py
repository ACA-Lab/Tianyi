"""Estimate depth and world points from a causal sequence of RGB frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from stream3r.models.components.utils.load_fn import load_and_preprocess_images
from stream3r.models.stream3r import STream3R


def load_model(*, device="cuda"):
    checkpoint = json.loads(Path(__file__).with_name("config.json").read_text())[
        "checkpoint"
    ]
    path = snapshot_download(
        **checkpoint, allow_patterns=["config.json", "model.safetensors"]
    )
    return STream3R.from_pretrained(path).to(device).eval()


@torch.inference_mode()
def infer_scene(model, paths, *, device="cuda"):
    images = load_and_preprocess_images([str(path) for path in paths]).to(device)
    predictions = model(images, mode="causal")
    return {
        name: value.detach().float().cpu().numpy()
        for name, value in predictions.items()
        if torch.is_tensor(value)
    }


def depth_maps(arrays):
    return arrays["depth"][0, ..., 0]


def main(loader=load_model, predict=infer_scene):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predictions = predict(loader(), args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **predictions)


if __name__ == "__main__":
    main()

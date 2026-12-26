"""Single-view depth inference with Depth Anything 3."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from depth_anything_3.api import DepthAnything3
from huggingface_hub import snapshot_download


def load(config_file, *, device="cuda"):
    config = json.loads(config_file.read_text())
    path = snapshot_download(
        **config["checkpoint"], allow_patterns=["config.json", "model.safetensors"]
    )
    return DepthAnything3.from_pretrained(path).to(device).eval()


@torch.inference_mode()
def depth(model, image, resolution):
    output = model.inference(
        [image], process_res=resolution, process_res_method="upper_bound_resize"
    )
    return np.asarray(output.depth[0], dtype=np.float32)


def main(load_model, predict):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = predict(load_model(), str(args.image))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, result)

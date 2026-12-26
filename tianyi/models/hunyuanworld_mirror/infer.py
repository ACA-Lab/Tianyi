"""Estimate multi-view geometry with HunyuanWorld-Mirror."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from src.models.models.worldmirror import WorldMirror
from src.utils.inference_utils import prepare_images_to_tensor


def load_model(device="cuda"):
    checkpoint = json.loads(Path(__file__).with_name("config.json").read_text())[
        "checkpoint"
    ]
    source = Path(
        snapshot_download(
            **checkpoint, allow_patterns=["config.json", "model.safetensors"]
        )
    )
    model = WorldMirror(**json.loads((source / "config.json").read_text()))
    model.load_state_dict(load_file(source / "model.safetensors"), strict=True)
    return model.eval().to(device)


@torch.no_grad()
def infer_scene(model, paths):
    device = next(model.parameters()).device
    images = prepare_images_to_tensor(
        [str(path) for path in paths], target_size=518, resize_strategy="crop"
    ).to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        predictions = model({"img": images}, cond_flags=[0, 0, 0], is_inference=True)
    names = [
        "depth",
        "depth_conf",
        "camera_poses",
        "camera_intrs",
        "pts3d",
        "pts3d_conf",
        "normals",
        "normals_conf",
    ]
    return {name: predictions[name].float().cpu().numpy() for name in names}


def depth_maps(arrays):
    return arrays["depth"][0, ..., 0]


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    arrays = infer_scene(load_model(device), args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)


if __name__ == "__main__":
    main()

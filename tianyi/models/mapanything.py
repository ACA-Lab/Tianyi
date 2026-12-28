"""Multi-view depth and camera inference with MapAnything."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from mapanything.models import MapAnything
from mapanything.utils.image import load_images


def load(config_file, *, device="cuda"):
    checkpoint = json.loads(config_file.read_text())["checkpoint"]
    directory = snapshot_download(
        **checkpoint, allow_patterns=["config.json", "model.safetensors"]
    )
    return MapAnything.from_pretrained(directory).to(device).eval()


@torch.inference_mode()
def infer_scene(model, paths):
    views = load_images([str(path) for path in paths])
    predictions = model.infer(
        views,
        memory_efficient_inference=True,
        minibatch_size=1,
        use_amp=True,
        amp_dtype="bf16",
        apply_mask=True,
        mask_edges=True,
        apply_confidence_mask=False,
    )
    arrays = {}
    for i, view in enumerate(predictions):
        arrays[f"depth_{i}"] = view["depth_z"].detach().cpu().float().numpy().squeeze()
        arrays[f"camera_{i}"] = view["camera_poses"].detach().cpu().float().numpy()
        arrays[f"intrinsics_{i}"] = view["intrinsics"].detach().cpu().float().numpy()
    return arrays


def depth_maps(arrays):
    return [value for key, value in arrays.items() if key.startswith("depth_")]


def seed_run(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def main(load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    seed_run(args.seed)
    output = infer_scene(load_model(), args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)

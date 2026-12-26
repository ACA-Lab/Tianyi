"""Reconstruct a scene with VGG-T³ and one test-time update."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from vggttt.nets.vggt.img import load_and_preprocess_images
from vggttt.nets.vggt.models.vggt import VGGT


def load_model(device="cuda"):
    checkpoint = json.loads(Path(__file__).with_name("config.json").read_text())[
        "checkpoint"
    ]
    root = Path(
        snapshot_download(
            **checkpoint, allow_patterns=["config.json", "model.safetensors"]
        )
    )
    config = json.loads((root / "config.json").read_text())
    # This checkpoint already includes the VGGT warm-start parameters.
    config["init_weights"] = None
    model = VGGT(**config)
    weights = load_file(root / "model.safetensors")
    for i in range(len(model.aggregator.global_blocks)):
        # The author stores this tied convolution once under its second name.
        key = f"aggregator.global_blocks.{i}.attn.short_conv_qkv.2"
        weights[f"{key}.conv.weight"] = weights[f"{key}.conf.weight"]
    model.load_state_dict(weights, strict=True)
    return model.eval().to(device)


def infer_scene(model, paths):
    device = next(model.parameters()).device
    images = load_and_preprocess_images([str(path) for path in paths]).to(device)
    predictions = model.infer(images, num_ttt_steps=1)
    return {
        name: value.detach().float().cpu().numpy()
        if torch.is_tensor(value)
        else np.asarray(value)
        for name, value in predictions.items()
    }


def depth_maps(arrays):
    return arrays["depth"][..., 0]


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    arrays = infer_scene(load_model(device), args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)


if __name__ == "__main__":
    main()

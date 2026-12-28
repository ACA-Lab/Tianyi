"""Predict two point maps in the coordinate system of the first view with SLAM3R."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from huggingface_hub import snapshot_download
from slam3r.models import Image2PointsModel
from slam3r.utils.image import load_images


def load_model(model_class, config_path, device="cuda"):
    checkpoint = json.loads(config_path.read_text())["checkpoint"]
    weights = snapshot_download(
        **checkpoint, allow_patterns=["config.json", "model.safetensors"]
    )
    return model_class.from_pretrained(weights, local_files_only=True).to(device).eval()


def load_views(paths, device="cuda"):
    # The upstream loader sorts image paths by their numeric suffix.
    with TemporaryDirectory() as directory:
        ordered_paths = []
        for index, path in enumerate(paths):
            image = Path(directory) / f"frame{index:06d}.png"
            image.symlink_to(Path(path).resolve(strict=True))
            ordered_paths.append(str(image))
        views = load_images(ordered_paths, size=224, verbose=False)
    for view in views:
        for name, value in view.items():
            if isinstance(value, (torch.Tensor, np.ndarray)):
                view[name] = torch.as_tensor(value, device=device)
    return views


def point_map(view):
    return view["pts3d"] if "pts3d" in view else view["pts3d_in_other_view"]


def to_arrays(predictions):
    arrays = {}
    for i, view in enumerate(predictions):
        arrays[f"points{i}"] = point_map(view).float().cpu().numpy()
        arrays[f"confidence{i}"] = view["conf"].float().cpu().numpy()
    return arrays


@torch.inference_mode()
def infer_scene(paths, device="cuda"):
    model = load_model(
        Image2PointsModel, Path(__file__).with_name("config.json"), device
    )
    return to_arrays(model(load_views(paths, device), ref_id=0))


def run(predict, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arrays = predict([args.first, args.second])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)


if __name__ == "__main__":
    run(infer_scene, __doc__)

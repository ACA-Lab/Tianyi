"""Estimate relative camera poses from image pairs with Reloc3r-512."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from reloc3r.reloc3r_relpose import Reloc3rRelpose, inference_relpose
from reloc3r.utils.image import check_images_shape_format, load_images


def load_model(device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    checkpoint = snapshot_download(**config["checkpoint"])
    model = Reloc3rRelpose.from_pretrained(checkpoint, local_files_only=True)
    return model.to(device).eval(), config["image_size"]


@torch.inference_mode()
def predict_pairs(model, image_size, images):
    device = next(model.parameters()).device
    pairs = list(combinations(range(len(images)), 2))
    poses = []
    for first, second in pairs:
        views = load_images(
            [str(images[first]), str(images[second])], size=image_size, verbose=False
        )
        views = check_images_shape_format(views, device)
        for view in views:
            image = view["img"]
            if image.shape[-2] > image.shape[-1]:
                # ManyAR expects landscape storage and the original true_shape.
                view["img"] = image.transpose(-2, -1)
        pose = inference_relpose(views, model, device)[0]
        poses.append(pose.float().cpu().numpy())
    return np.stack(poses), np.array(pairs)


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.images) < 2:
        parser.error("--images requires at least two views")
    model, image_size = load_model(device)
    poses, pairs = predict_pairs(model, image_size, args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, raw_pose2to1=poses, pair_indices=pairs)


if __name__ == "__main__":
    main()

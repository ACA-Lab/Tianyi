"""Recover camera poses and focal lengths from multiple images with Fast3R."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fast3r.camera_pose_api import estimate_camera_poses
from fast3r.dust3r.inference_multiview import inference
from fast3r.dust3r.utils.image import load_images
from fast3r.models.fast3r import Fast3R
from huggingface_hub import snapshot_download


def load_model(device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    snapshot = snapshot_download(**config["checkpoint"])
    return Fast3R.from_pretrained(snapshot).to(device).eval(), config


@torch.inference_mode()
def predict_poses(model, config, paths, *, device="cuda"):
    images = load_images(
        [str(path) for path in paths], size=config["image_size"], verbose=False
    )
    result = inference(
        images,
        model,
        torch.device(device),
        dtype=torch.float32,
        verbose=False,
        profiling=False,
    )
    poses, focals = estimate_camera_poses(
        result["preds"],
        niter_PnP=config["pnp_iterations"],
        focal_length_estimation_method="first_view_from_global_head",
    )
    return {
        "camera_to_world": np.asarray(poses[0], dtype=np.float32),
        "focals": np.asarray(focals[0], dtype=np.float32),
        "pnp_failed": np.asarray([focal is None for focal in focals[0]]),
    }


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.images) < 2:
        parser.error("--images requires at least two views")
    model, config = load_model(device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, **predict_poses(model, config, args.images, device=device)
    )


if __name__ == "__main__":
    main()

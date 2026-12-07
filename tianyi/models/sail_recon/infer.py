"""Estimate world-to-camera poses from ordered views with SAIL-Recon."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from sailrecon.models.sail_recon import SailRecon
from sailrecon.utils.load_fn import load_and_preprocess_images


def load_model(device="cuda"):
    torch.manual_seed(417)
    np.random.seed(417)
    random.seed(417)
    checkpoint = hf_hub_download(
        "HKUST-SAIL/SAIL-Recon",
        "sailrecon.pt",
        revision="a1a19b873cef76e1869a6e6e53aef308254cb3bc",
    )
    model = SailRecon(kv_cache=True)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def predict(model, paths):
    device = next(model.parameters()).device
    images = load_and_preprocess_images([str(path) for path in paths]).to(device)
    poses = []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        model.tmp_forward(images)
        for batch in images.split(20):
            predictions = model.reloc(batch, memory_save=False)
            poses.extend(entry["extrinsic"][0].cpu().numpy() for entry in predictions)
    return np.stack(poses)


def save_poses(model, paths, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, poses_w2c=predict(model, paths))


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, nargs="+")
    source.add_argument(
        "--scenes", type=Path, help="Directory of scene folders containing JPEGs"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="NPZ file or batch output directory"
    )
    args = parser.parse_args()
    model = load_model(device=device)
    if args.images:
        save_poses(model, args.images, args.output)
    else:
        for scene in sorted(args.scenes.iterdir()):
            save_poses(
                model, sorted(scene.glob("*.jpg")), args.output / f"{scene.name}.npz"
            )


if __name__ == "__main__":
    main()

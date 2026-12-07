"""Infer point maps for eight RGB views with MV-DUSt3R."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dust3r.inference import inference_mv
from dust3r.model import AsymmetricCroCo3DStereoMultiView
from dust3r.utils.image import load_images
from huggingface_hub import hf_hub_download


def load_model(device="cuda"):
    checkpoint = json.loads(Path(__file__).with_name("config.json").read_text())[
        "checkpoint"
    ]
    path = hf_hub_download(**checkpoint)
    return AsymmetricCroCo3DStereoMultiView.from_pretrained(path).to(device).eval()


@torch.inference_mode()
def infer_scene(model, paths):
    views = load_images(
        [str(path) for path in paths], size=224, n_frame=8, verbose=False
    )
    for view in views:
        view["true_shape"] = torch.from_numpy(view["true_shape"]).long()
    # The eight-view demo brings views 3 and 6 forward after the reference.
    views = [views[i] for i in (0, 3, 6, 1, 4, 5, 2, 7)]
    device = next(model.parameters()).device
    output = inference_mv(views, model, device, verbose=False)
    ref = output["pred1"]
    arrays = {
        "reference_pts3d": ref["pts3d"].cpu().numpy(),
        "reference_conf": ref["conf"].cpu().numpy(),
    }
    for i, view in enumerate(output["pred2s"]):
        arrays[f"other_pts3d_{i}"] = view["pts3d_in_other_view"].cpu().numpy()
        arrays[f"other_conf_{i}"] = view["conf"].cpu().numpy()
    return arrays


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs=8, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    arrays = infer_scene(load_model(device), args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)


if __name__ == "__main__":
    main()

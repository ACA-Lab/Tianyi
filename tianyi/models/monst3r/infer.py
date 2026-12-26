"""Estimate a point map and confidence from two RGB images with MonST3R."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dust3r.image_pairs import make_pairs
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.image import load_images
from huggingface_hub import snapshot_download


def load_model(device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    path = snapshot_download(**config)
    return AsymmetricCroCo3DStereo.from_pretrained(path).to(device).eval()


@torch.inference_mode()
def predict(model, first, second, *, device="cuda"):
    images = load_images([str(first), str(second)], size=512, verbose=False)
    pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=False)
    output = inference(pairs, model, device, batch_size=1, verbose=False)["pred1"]
    points = output["pts3d"][0].float().cpu().numpy()
    confidence = output["conf"][0].float().cpu().numpy()
    return points, confidence


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True, type=Path)
    parser.add_argument("--second", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    points, confidence = predict(
        load_model(device), args.first, args.second, device=device
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, pts3d=points, confidence=confidence)


if __name__ == "__main__":
    main()

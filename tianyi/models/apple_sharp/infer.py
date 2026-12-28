"""Predict a 3D Gaussian scene from one image with Apple SHARP."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from sharp.models import PredictorParams, create_predictor
from sharp.utils.gaussians import save_ply

DEVICE = torch.device("cuda:0")
CONFIG = Path(__file__).with_name("config.json")


def load_model(device=DEVICE):
    config = json.loads(CONFIG.read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    return predictor.eval().to(device)


@torch.inference_mode()
def predict(model, pixels, focal):
    from sharp.cli.predict import predict_image

    return predict_image(model, pixels, focal, next(model.parameters()).device)


def main(device=DEVICE, *, predict_image=predict):
    from sharp.utils.io import load_rgb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pixels, _, focal = load_rgb(args.image)
    gaussians = predict_image(load_model(device), pixels, focal)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_ply(gaussians, focal, pixels.shape[:2], args.output)


if __name__ == "__main__":
    main()

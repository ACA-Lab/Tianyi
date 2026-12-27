"""Predict 23 virtual mIF marker maps from RGB H&E tiles."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from archs import gigatime
from PIL import Image

from tianyi.models.gigatime.channels import CHANNELS
from tianyi.models.modelscope_files import download_files

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@torch.inference_mode()
def predict(model, image):
    resized = cv2.resize(np.asarray(image), (512, 512), interpolation=cv2.INTER_LINEAR)
    normalized = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    device = next(model.parameters()).device
    tensor = (
        torch.from_numpy(normalized.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
    )
    logits = torch.empty((1, len(CHANNELS), 512, 512), device=device)
    for top in (0, 256):
        for left in (0, 256):
            patch = (..., slice(top, top + 256), slice(left, left + 256))
            logits[patch] = model(tensor[patch])
    return (logits.sigmoid()[0].cpu().numpy() > 0.5).astype(np.uint8)


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = download_files(**config["checkpoint"]) / "model.pth"
    torch.set_num_threads(8)
    torch.manual_seed(42)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    model = gigatime(len(CHANNELS), 3)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(device).eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in args.image:
        with Image.open(path) as source:
            masks = predict(model, source.convert("RGB"))
        np.save(args.output_dir / f"{path.stem}.npy", masks)


if __name__ == "__main__":
    main()

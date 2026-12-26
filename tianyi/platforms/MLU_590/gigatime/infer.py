"""Generate GigaTIME marker masks from H&E images."""

import argparse
import random
from hashlib import file_digest
from pathlib import Path

import cv2
import numpy as np
import torch
from archs import gigatime
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.platforms.MLU_590.precision import set_precision

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEVICE = "mlu:0"


def load_model():
    torch.set_num_threads(8)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.mlu.manual_seed_all(42)
    set_precision(convolution_tf32=False)
    torch.backends.cnnl.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    checkpoint = hf_hub_download(
        "prov-gigatime/GigaTIME",
        "model.pth",
        revision="a6556030bdb8071857559e12b921620aa1bbac5b",
    )
    with open(checkpoint, "rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    if digest != "d200308302c7fefd13b259c62de546f2c859c28d1079e9f67dc8808915d95d0c":
        raise ValueError("Unexpected GigaTIME checkpoint SHA-256")
    model = gigatime(23, 3)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval().to(DEVICE)


@torch.inference_mode()
def predict(model, image):
    resized = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
    normalized = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    inputs = torch.from_numpy(normalized.transpose(2, 0, 1).copy())[None].to(DEVICE)
    logits = torch.zeros((1, 23, 512, 512), device=DEVICE, dtype=torch.float32)
    for y in (0, 256):
        for x in (0, 256):
            tile = np.s_[:, :, y : y + 256, x : x + 256]
            logits[tile] = model(inputs[tile])
    return (torch.sigmoid(logits)[0].cpu().numpy() > 0.5).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--image-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    paths = [args.image] if args.image else sorted(args.image_dir.glob("*.png"))
    if not paths:
        parser.error("--image-dir must contain PNG images")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model()
    for path in paths:
        with Image.open(path) as image:
            prediction = predict(model, np.asarray(image.convert("RGB")))
        np.save(args.output_dir / f"{path.stem}.npy", prediction)


if __name__ == "__main__":
    main()

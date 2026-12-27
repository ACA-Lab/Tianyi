"""Predict surface normals from an RGB image and camera intrinsics."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from models.dsine.v02 import DSINE_v02
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms.functional import normalize
from utils import utils


def load_model(device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    path = hf_hub_download(**config["checkpoint"])
    net = DSINE_v02(SimpleNamespace(**config["architecture"])).to(device)
    return utils.load_checkpoint(path, net).eval()


@torch.inference_mode()
def predict(model, image, intrinsics):
    device = next(model.parameters()).device
    rgb = np.array(image.convert("RGB"), dtype=np.float32) / 255
    height, width = rgb.shape[:2]
    padding = utils.get_padding(height, width)
    left, _, top, _ = padding
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device)
    tensor = normalize(
        F.pad(tensor, padding), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    )
    camera = torch.from_numpy(intrinsics.astype(np.float32))[None].to(device)
    camera[:, 0, 2] += left
    camera[:, 1, 2] += top
    normals = model(tensor, intrins=camera)[-1][
        0, :, top : top + height, left : left + width
    ]
    return normals.permute(1, 2, 0).cpu().numpy()


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--intrinsics",
        type=Path,
        required=True,
        help="3 × 3 camera matrix in NumPy format",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = load_model(device)
    with Image.open(args.image) as image:
        normals = predict(model, image, np.load(args.intrinsics))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, normals)


if __name__ == "__main__":
    main()

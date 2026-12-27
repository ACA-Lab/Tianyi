"""Generate a satellite-view surface model and RGB prediction with Sat3DGen."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import load_file
from source.generator import Sat3DGen
from torchvision import transforms
from torchvision.utils import save_image

REPO = "qian43/Sat3DGen"
REVISION = "fa0ed75aff7f42dcd749764787c0184fcab0b12c"
WEIGHTS = "diffusion_pytorch_model.safetensors"
DINO_LAYER = "unet_model.dino_model.layer."
DINO_MODEL_LAYER = "unet_model.dino_model.model.layer."


def build_model():
    directory = Path(
        snapshot_download(
            REPO, revision=REVISION, allow_patterns=["config.json", WEIGHTS]
        )
    )
    Sat3DGen._skip_backbone_weights = True
    try:
        model = Sat3DGen.from_config(Sat3DGen.load_config(directory))
    finally:
        Sat3DGen._skip_backbone_weights = False
    state = load_file(directory / WEIGHTS, device="cpu")
    # Transformers 5.8 nests the published DINOv3 layers under model.layer.
    mapped = {
        DINO_MODEL_LAYER + key[len(DINO_LAYER) :]
        if key.startswith(DINO_LAYER)
        else key: value
        for key, value in state.items()
    }
    if len(mapped) != len(state):
        raise ValueError("Overlapping DINOv3 checkpoint keys")
    model.load_state_dict(mapped, strict=True)
    return model


def load_model():
    return build_model().to("cuda:0").eval()


@torch.no_grad()
def predict(model, image):
    side = model.unet_model.patch_size * 16
    transform = transforms.Compose(
        [
            transforms.Resize(
                (side, side), interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    with Image.open(image) as source:
        tensor = (
            transform(source.convert("RGB"))
            .unsqueeze(0)
            .to(next(model.parameters()).device)
        )
    planes = model.from_sat_to_triplane(tensor)
    return model.from_3D_to_results(
        planes, syn_pano=False, syn_sat=True, random_sat_crop=False
    ).sat_output


def main(load=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/sat3dgen"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    satellite = predict(load(), args.image)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_image(satellite.feature_raw[:, :3].cpu(), args.output_dir / "pred_satrgb.png")
    dsm = ((2 - satellite.image_depth) / 2).squeeze().cpu().numpy()
    np.savez_compressed(args.output_dir / "prediction.npz", dsm)


if __name__ == "__main__":
    main()

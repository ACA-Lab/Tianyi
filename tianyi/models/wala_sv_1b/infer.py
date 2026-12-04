"""Reconstruct a wavelet-based 3D mesh from one image with WaLa-SV-1B."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from pytorch_lightning import seed_everything
from src.dataset_utils import get_image_transform_latent_model, get_singleview_data
from src.model_utils import Model

CONFIG = Path(__file__).with_name("config.json")


def load_model():
    checkpoint = Path(
        snapshot_download(
            **json.loads(CONFIG.read_text()),
            allow_patterns=["args.json", "checkpoint.ckpt"],
        )
    )
    return Model.from_pretrained(str(checkpoint / "checkpoint.ckpt"))


def export_mesh(model, image, output, seed=42, scale=3.0, steps=100):
    data = get_singleview_data(
        image_file=image,
        image_transform=get_image_transform_latent_model(),
        device=model.device,
        image_over_white=False,
    )
    seed_everything(seed, workers=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.set_inference_fusion_params(scale, steps)
    model.test_inference(
        data, 0, output.stem, save_dir=output.parent, output_format="obj"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale", type=float, default=3.0)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if args.output.suffix != ".obj":
        parser.error("--output must end in .obj")
    export_mesh(
        load_model(), args.image, args.output, args.seed, args.scale, args.steps
    )


if __name__ == "__main__":
    main()

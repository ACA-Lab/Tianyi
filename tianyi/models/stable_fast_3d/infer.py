"""Reconstruct a textured GLB from a foreground image with Stable Fast 3D."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_model as load_weights
from sf3d.system import SF3D


def load_model(*, device="cuda"):
    settings = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(snapshot_download(**settings["checkpoint"]))
    config = OmegaConf.load(checkpoint / "config.yaml")
    config.image_tokenizer.pretrained_model_name_or_path = snapshot_download(
        **settings["image_encoder"]
    )
    # The SF3D checkpoint contains the CLIP estimator's weights.
    config.image_estimator.pretrain = ""
    OmegaConf.resolve(config)
    model = SF3D(config)
    load_weights(model, str(checkpoint / "model.safetensors"))
    return model.to(device).eval()


def export_mesh(model, image_path, output):
    with Image.open(image_path) as source:
        image = source.convert("RGBA")
    if image.getchannel("A").getextrema() == (255, 255):
        raise ValueError("The input image needs a foreground alpha mask")
    with torch.no_grad(), torch.autocast(model.device.type, dtype=torch.bfloat16):
        mesh, _ = model.run_image(
            [image], bake_resolution=512, remesh="none", vertex_count=-1
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output), include_normals=True)


def main(model_loader=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export_mesh(model_loader(), args.image, args.output)


if __name__ == "__main__":
    main()

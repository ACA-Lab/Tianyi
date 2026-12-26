"""Reconstruct a textured GLB from a foreground image with Stable Fast 3D."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_model as load_weights

from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/stable_fast_3d/config.json"
CHECKPOINT = "a3416e1cf654e7d4f5e75f116cec2c3f0a14501a77d30c2f6068bbda178de388"


def load_model():
    from sf3d.system import SF3D

    from tianyi.platforms.MLU_590.stable_fast_3d.texture_baker import (
        TextureBakerCPUBridge,
    )

    set_precision()
    settings = json.loads(CONFIG.read_text())
    checkpoint = Path(snapshot_download(**settings["checkpoint"]))
    with (checkpoint / "model.safetensors").open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != CHECKPOINT:
            raise ValueError("Unexpected Stable Fast 3D checkpoint SHA-256")
    config = OmegaConf.load(checkpoint / "config.yaml")
    config.image_tokenizer.pretrained_model_name_or_path = snapshot_download(
        **settings["image_encoder"]
    )
    config.image_estimator.pretrain = ""
    OmegaConf.resolve(config)
    model = SF3D(config)
    load_weights(model, str(checkpoint / "model.safetensors"), strict=True)
    model.to("mlu").eval()
    model.baker = TextureBakerCPUBridge()
    return model


def export_mesh(model, image_path, output):
    with Image.open(image_path) as source:
        image = source.convert("RGBA")
    if image.getchannel("A").getextrema() == (255, 255):
        raise ValueError("The input image needs a foreground alpha mask")
    with torch.no_grad(), torch.autocast("mlu", dtype=torch.bfloat16):
        mesh, _ = model.run_image(
            [image], bake_resolution=512, remesh="none", vertex_count=-1
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output), include_normals=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.image:
        if args.output is None:
            parser.error("--image requires --output")
        samples = [(args.image, args.output)]
    else:
        samples = [
            (Path(item["image"]), Path(item["mesh"]))
            for item in json.loads(args.manifest.read_text())
        ]
    model = load_model()
    for image, output in samples:
        export_mesh(model, image, output)


if __name__ == "__main__":
    main()

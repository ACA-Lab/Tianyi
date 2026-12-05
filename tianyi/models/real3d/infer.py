"""Export a Real3D mesh from a single foreground image."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image

CONFIG = Path(__file__).with_name("config.json")


def load_model(config):
    from tsr.system import TSR

    checkpoint = snapshot_download(**config["checkpoint"])
    model = TSR.from_pretrained(
        checkpoint,
        config_name="config.yaml",
        weight_name="model_both_trained_v1.ckpt",
    )
    model.renderer.set_chunk_size(config["chunk_size"])
    return model.to("cuda:0")


def prepare_image(path, foreground_ratio):
    from tsr.utils import resize_foreground

    with Image.open(path) as image:
        resized = resize_foreground(image.convert("RGBA"), foreground_ratio)
    rgba = np.array(resized, dtype=np.float32) / 255.0
    alpha = rgba[:, :, 3:4]
    rgb = rgba[:, :, :3] * alpha + (1 - alpha) * 0.5
    return Image.fromarray((rgb * 255.0).astype(np.uint8))


def reconstruct(model, path, output, config, seed):
    image = prepare_image(path, config["foreground_ratio"])
    torch.manual_seed(seed)
    with torch.no_grad():
        scene = model.get_latent_from_img([image], device="cuda:0")
    mesh = model.extract_mesh(scene, resolution=config["mesh_resolution"])[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    reconstruct(load_model(config), args.image, args.output, config, args.seed)


if __name__ == "__main__":
    main()

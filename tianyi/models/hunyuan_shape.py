"""Generate a Hunyuan3D mesh from one RGB or RGBA image."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image


class ShapeGenerator:
    def __init__(self, pipeline_type, config_path):
        config = json.loads(config_path.read_text())
        torch.manual_seed(config["seed"])
        model_dir = snapshot_download(**config["checkpoint"])
        self.pipeline = pipeline_type.from_pretrained(model_dir, **config["loader"])

    def export(self, image, output):
        with Image.open(image) as source:
            self.save_mesh(source.convert("RGBA"), output)

    def save_mesh(self, inputs, output, **kwargs):
        mesh = self.pipeline(image=inputs, **kwargs)[0]
        output.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(output)


def run(load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    load_model().export(args.image, args.output)

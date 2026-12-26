"""Reconstruct a textured OBJ mesh from a single RGB image with VFusion3D."""

import argparse
import json
import os
import random
import shutil
import sys
from functools import partial
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoImageProcessor, Dinov2Config, Dinov2Model


def load_model(config_path, *, device="cuda"):
    config = json.loads(config_path.read_text())
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    dino = snapshot_download(**config["image_encoder"])

    # Import the upstream model modules without its package-level installer.
    package = ModuleType("vfusion_native")
    package.__path__ = [str(checkpoint)]
    sys.modules[package.__name__] = package
    wrapper = import_module("vfusion_native.dino_wrapper2")
    modeling = import_module("vfusion_native.modeling")

    def build_encoder(_name):
        processor = AutoImageProcessor.from_pretrained(
            dino, local_files_only=True, use_fast=False
        )
        processor.do_center_crop = False
        model = Dinov2Model(Dinov2Config.from_pretrained(dino, local_files_only=True))
        return model, processor

    wrapper.DinoWrapper._build_dino = staticmethod(build_encoder)
    torch.set_num_threads(4)
    architecture = modeling.LRMGeneratorConfig(
        **json.loads((checkpoint / "config.json").read_text())
    )
    model = modeling.LRMGenerator(architecture)
    model.load_state_dict(load_file(checkpoint / "model.safetensors"), strict=True)
    model = model.to(device).eval()
    model.synthesizer.forward_points = partial(
        model.synthesizer.forward_points, chunk_size=32768
    )
    return model


@torch.inference_mode()
def export_mesh(model, image, output, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    with Image.open(image) as source:
        pixels = np.asarray(source.convert("RGB").resize((512, 512))).copy()
    cpu_image = torch.from_numpy(pixels).permute(2, 0, 1).float().div(255)[None]
    inputs = cpu_image.to(next(model.parameters()).device)
    camera = inputs.new_tensor(
        [[0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0.75, 0.75, 0.5, 0.5]]
    )
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # The author's exporter writes awesome_mesh.obj in its working directory.
    previous = Path.cwd()
    with TemporaryDirectory() as directory:
        try:
            os.chdir(directory)
            _, mesh = model(inputs, camera, export_mesh=True, mesh_size=128)
            shutil.move(mesh, output)
        finally:
            os.chdir(previous)


def main(config_path, *, load=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    export_mesh(load(config_path), args.image, args.output, args.seed)


if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"))

"""Reconstruct a geometry-only character mesh from a single image."""

import argparse
import json
import random
import subprocess
from pathlib import Path

import lrm
import numpy as np
import torch
from huggingface_hub import snapshot_download
from lrm.utils.config import load_config
from PIL import Image

from tianyi.models.modelscope_files import download_files

SOURCE = Path("/opt/tianyi/character-gen/3D_Stage")


def reconstruct(views, weights, output, seed, *, device="cuda"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    getattr(torch, device).manual_seed_all(seed)
    config = load_config(str(SOURCE / "configs/infer.yaml"), makedirs=False)
    config.system.weights = str(weights / "lrm.ckpt")
    config.system.image_tokenizer.pretrained_model_name_or_path = str(weights / "base")
    config.system.renderer.tet_dir = str(SOURCE / "load/tets")
    config.system.exporter.output_path = str(output)
    config.system.exporter.visual = "vertex"
    config.system.exporter.save_uv = False
    config.system.exporter.save_texture = False
    system = lrm.find(config.system_cls)(config.system).to(device).eval()

    metadata = json.loads((SOURCE / "material/meta.json").read_text())
    matrices = [location["transform_matrix"] for location in metadata["locations"]]
    cameras = torch.as_tensor(np.asarray(matrices), dtype=torch.float32, device=device)
    frames = []
    for index in (1, 3, 0, 2):
        with Image.open(views / f"view_{index}.png") as frame:
            image = frame.convert("RGB").resize(
                (config.data.cond_width, config.data.cond_height)
            )
            frames.append(np.asarray(image, dtype=np.float32) / 255)
    images = torch.as_tensor(np.stack(frames), device=device)
    with torch.inference_mode():
        scene = system({"rgb_cond": images[None], "c2w_cond": cameras[None]})
        exported = system.exporter(["00"], scene)
    system.set_save_dir(str(output))
    for item in exported:
        getattr(system, f"save_{item.save_type}")(item.save_name, **item.params)
    return output / "model-00.obj"


def generate(image, output, seed=42, steps=20, *, device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = Path(
        snapshot_download(
            **config["checkpoint"],
            allow_patterns=[
                "2D_Stage/models/checkpoint/pytorch_model*.bin",
                "2D_Stage/models/image_encoder/*",
                "3D_Stage/models/*",
            ],
        )
    )
    base = download_files(**config["sd21"])
    views = output / "views"
    subprocess.run(
        [
            "charactergen-views",
            "--image",
            str(image),
            "--base",
            str(base),
            "--weights",
            str(weights / "2D_Stage/models"),
            "--output",
            str(views),
            "--seed",
            str(seed),
            "--steps",
            str(steps),
        ],
        check=True,
    )
    return reconstruct(views, weights / "3D_Stage/models", output, seed, device=device)


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    print(generate(args.image, args.output_dir, args.seed, args.steps, device=device))


if __name__ == "__main__":
    main()

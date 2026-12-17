"""Render a SceneDreamer landscape on MetaX C500."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from imaginaire.config import Config

from tianyi.models.scenedreamer import infer


def render_terrain(config, checkpoint, seed, terrain, output):
    model, state = infer.load_generator(config, checkpoint, seed)
    torch.cuda.empty_cache()
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)

    output.mkdir(parents=True, exist_ok=True)
    for name in ("heightmap.npy", "semanticmap.png", "treemap.png"):
        shutil.copyfile(terrain / name, output / name)
    model.voxel.next_world(device, str(output), state)
    camera = output / f"camera_{config.inference_args.camera_mode:02d}"
    camera.mkdir(exist_ok=True)
    style = torch.empty(1, model.style_dims, dtype=torch.float32, device=device)
    style.normal_(generator=rng)
    model.inference_givenstyle(style, str(camera), **vars(config.inference_args))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=infer.HERE / "landscape.yaml")
    parser.add_argument("--terrain-dir", type=Path)
    args = parser.parse_args()
    spec = json.loads((infer.HERE / "config.json").read_text())
    checkpoint = hf_hub_download(**spec["checkpoint"])
    config = Config(str(args.config))
    output = args.output_dir.resolve()
    if args.terrain_dir is None:
        infer.generate(config, checkpoint, args.seed, output)
    else:
        render_terrain(config, checkpoint, args.seed, args.terrain_dir, output)


if __name__ == "__main__":
    main()

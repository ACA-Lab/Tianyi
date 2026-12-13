"""Render an unconditional landscape with the published SceneDreamer generator."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download
from imaginaire.config import Config
from imaginaire.utils.trainer import get_model_optimizer_and_scheduler

from tianyi.platforms.MLU_590.precision import set_precision

HERE = Path(__file__).resolve().parents[3] / "models/scenedreamer"
TERRAIN = Path("/opt/tianyi/scenedreamer/terrain_generator.py")


def load_generator(config, checkpoint, seed):
    set_precision()
    torch.backends.cnnl.deterministic = config.cudnn.deterministic
    wrapped = get_model_optimizer_and_scheduler(config, seed=seed, generator_only=True)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    wrapped.load_state_dict(state["net_G"])
    return wrapped.module.eval().requires_grad_(False), state


@torch.inference_mode()
def generate(config, checkpoint, seed, output_dir):
    model, state = load_generator(config, checkpoint, seed)
    torch.mlu.empty_cache()
    device = torch.device("mlu:0")
    rng = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    torch.mlu.manual_seed(seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            TERRAIN,
            "--size",
            str(model.voxel.sample_size),
            "--seed",
            str(seed),
            "--outdir",
            output_dir,
        ],
        cwd=TERRAIN.parent,
        check=True,
    )
    model.voxel.next_world(device, str(output_dir), state)
    camera = output_dir / f"camera_{config.inference_args.camera_mode:02d}"
    camera.mkdir(exist_ok=True)
    style = torch.empty(1, model.style_dims, dtype=torch.float32, device=device)
    style.normal_(generator=rng)
    model.inference_givenstyle(style, str(camera), **vars(config.inference_args))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "landscape.yaml")
    args = parser.parse_args()
    spec = json.loads((HERE / "config.json").read_text())
    checkpoint = hf_hub_download(**spec["checkpoint"])
    generate(Config(str(args.config)), checkpoint, args.seed, args.output_dir.resolve())


if __name__ == "__main__":
    main()

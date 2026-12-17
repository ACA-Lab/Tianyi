"""Reconstruct a CraftsMan mesh on MLU590."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf

REPO_ID = "craftsman3d/craftsman"
REVISION = "df4ddf7544cc2e75c5d24cb8605d8e91f0fa4abc"


def load_pipeline():
    sys.modules["deepspeed"] = None
    sys.modules["transformer_engine"] = None
    sys.modules["xformers"] = None
    sys.modules["peft"] = None
    from craftsman import CraftsManPipeline

    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    model = Path(
        snapshot_download(
            REPO_ID, revision=REVISION, allow_patterns=["config.yaml", "model.ckpt"]
        )
    )
    config = OmegaConf.load(model / "config.yaml")
    config.system_type = "shape-diffusion-system"
    config.system.condition_model_type = "clip-dinov2-embedder"
    with TemporaryDirectory(prefix="craftsman-") as temporary:
        directory = Path(temporary)
        OmegaConf.save(config, directory / "config.yaml")
        (directory / "model.ckpt").symlink_to(model / "model.ckpt")
        return CraftsManPipeline.from_pretrained(
            str(directory), device="mlu:0", torch_dtype=torch.float32
        )


def reconstruct(pipeline, image, output, seed=417):
    result = pipeline(
        str(image),
        num_inference_steps=25,
        guidance_scale=7.5,
        mc_depth=7,
        seed=seed,
        force_remove_background=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    result.meshes[0].export(str(output))


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct an OBJ mesh from one image using CraftsMan."
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=417)
    args = parser.parse_args()
    reconstruct(load_pipeline(), args.image, args.output, args.seed)


if __name__ == "__main__":
    main()

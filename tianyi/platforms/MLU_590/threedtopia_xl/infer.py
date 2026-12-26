"""Reconstruct a textured GLB with 3DTopia-XL on MLU590."""

import argparse
import json
import os
import shutil
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download
from PIL import Image

from .ops import install_3d_zeros_grid_sample

AUTHOR = Path("/opt/3dtopia-xl")
CONFIG = Path(__file__).resolve().parents[3] / "models/threedtopia_xl/config.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output.resolve()

    config = json.loads(CONFIG.read_text())
    weights = {
        key: hf_hub_download(
            config["repo_id"], filename=config[key], revision=config["revision"]
        )
        for key in ("dit_checkpoint", "vae_checkpoint")
    }
    with TemporaryDirectory(prefix="3dtopia-xl-") as temporary:
        work = Path(temporary)
        inputs = work / "input"
        inputs.mkdir()
        with Image.open(args.image) as source:
            image = source.convert("RGBA")
            if image.getchannel("A").getextrema()[0] == 255:
                image.putalpha(254)
            image.save(inputs / "object.png")

        os.chdir(AUTHOR)
        from inference import main as reconstruct
        from omegaconf import OmegaConf

        torch.backends.mlu.matmul.allow_tf32 = True
        torch.backends.mlu.custom.allow_tf32 = False
        torch.backends.cnnl.allow_tf32 = True
        warnings.filterwarnings(
            "error",
            message=r"The operator .* is not currently supported on the MLU backend.*",
        )
        install_3d_zeros_grid_sample()
        settings = OmegaConf.merge(
            OmegaConf.load("configs/inference_dit.yml"),
            {
                "checkpoint_path": weights["dit_checkpoint"],
                "model": {"vae_checkpoint_path": weights["vae_checkpoint"]},
                "inference": {"input_dir": str(inputs)},
                "root_data_dir": str(work),
                "global_seed": args.seed,
            },
        )
        reconstruct(settings)
        mesh = work / "inference/3dtopia-xl-sview/inference_folder/object/pbr_mesh.glb"
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(mesh, output)


if __name__ == "__main__":
    main()

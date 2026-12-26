"""Generate a mesh sequence from ordered images with Sculpt4D."""

import argparse
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf

from tianyi.platforms.MLU_590.precision import set_precision

SOURCE = Path("/opt/tianyi/sculpt4d")
SCULPT4D = "TencentARC/Sculpt4D"
SCULPT4D_REVISION = "8783aa31ea7574de21e22065b8f1a9a576d6e6ec"
BASE = "tencent/Hunyuan3D-2.1"
BASE_REVISION = "0b94677654c57bb9a6b6845cd7b704ccf551d327"
DINO = "facebook/dinov2-large"
DINO_REVISION = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"


def prepare_config():
    checkpoint = Path(
        snapshot_download(
            SCULPT4D, revision=SCULPT4D_REVISION, allow_patterns=["blockmask_bf16/*"]
        )
    )
    base = snapshot_download(
        BASE,
        revision=BASE_REVISION,
        allow_patterns=[
            "hunyuan3d-dit-v2-1/config.yaml",
            "hunyuan3d-dit-v2-1/model.fp16.ckpt",
            "hunyuan3d-vae-v2-1/config.yaml",
            "hunyuan3d-vae-v2-1/model.fp16.ckpt",
        ],
    )
    dino = snapshot_download(
        DINO,
        revision=DINO_REVISION,
        allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"],
    )

    config = OmegaConf.load(SOURCE / "configs/4d_config_8.yaml")
    model = config.model.params
    model.first_stage_config.from_pretrained = base
    model.denoiser_cfg.from_pretrained = base
    model.cond_stage_config.params.main_image_encoder.kwargs.version = dino
    return config, checkpoint / "blockmask_bf16"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_precision()
    config, checkpoint = prepare_config()
    script = SOURCE / "inference_4d.py"
    torch.manual_seed(args.seed)
    torch.mlu.manual_seed_all(args.seed)
    with TemporaryDirectory() as directory:
        settings = Path(directory) / "sculpt4d.yaml"
        OmegaConf.save(config, settings)
        sys.argv = [
            str(script),
            "--config",
            str(settings),
            "--ckpt_path",
            str(checkpoint),
            "--input_dir",
            str(args.input_dir.resolve()),
            "--output_dir",
            str(args.output_dir.resolve()),
            "--num_steps",
            str(args.steps),
            "--guidance_scale",
            "5.0",
            "--noise_share_alpha",
            "1.0",
            "--mc_algo",
            "mc",
            "--dtype",
            "bf16",
        ]
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()

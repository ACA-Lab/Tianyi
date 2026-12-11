"""Generate an image with AWPortrait XL v1.1."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config, device="cuda:0"):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline
    from huggingface_hub import hf_hub_download, snapshot_download

    from tianyi.models.stable_diffusion_xl import BASE_CONFIG

    torch.set_num_threads(4)
    checkpoint = hf_hub_download(**config["checkpoint"])
    config_files = [
        name
        for name in BASE_CONFIG["allow_patterns"]
        if not name.endswith(".safetensors")
    ]
    base = snapshot_download(**{**BASE_CONFIG, "allow_patterns": config_files})
    pipe = StableDiffusionXLPipeline.from_single_file(
        checkpoint,
        config=base,
        torch_dtype=torch.float16,
        local_files_only=True,
        use_safetensors=True,
        add_watermarker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, **config["scheduler"]
    )
    pipe.vae.register_to_config(force_upcast=True)
    return pipe.to(device)


def main():
    for optional in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[optional] = None
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, CONFIG, __doc__)


if __name__ == "__main__":
    main()

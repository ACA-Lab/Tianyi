"""Generate images with AOM3 HLL4 Final on MLU590."""

import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.sd_initial_noise import generate_with_cuda_noise

CONFIG = Path(__file__).resolve().parents[3] / "models/aom3_hll4_final/config.json"


def load_pipeline(config):
    from diffusers import PNDMScheduler
    from diffusers.utils import import_utils

    from tianyi.models.aom3_hll4_final.infer import RetryNaNDecoder
    from tianyi.models.stable_diffusion import load_single_file

    import_utils._xformers_available = False
    vae = RetryNaNDecoder.from_single_file(
        hf_hub_download(**config["checkpoint"]),
        original_config=hf_hub_download(**config["original_config"]),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    pipe = load_single_file(
        config, device="mlu:0", scheduler_class=PNDMScheduler, vae=vae
    )
    use_fp16_group_norm(pipe.unet)
    use_fp16_group_norm(pipe.vae)
    return pipe


if __name__ == "__main__":
    for name in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[name] = None
    torch.set_num_threads(4)
    set_precision()
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate_with_cuda_noise,
        sampling_overrides={"generator_device": "mlu:0"},
    )

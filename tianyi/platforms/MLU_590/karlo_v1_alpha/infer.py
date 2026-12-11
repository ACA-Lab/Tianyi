"""Generate images with Karlo v1 Alpha on MLU590."""

import sys
from pathlib import Path

import torch
from diffusers.utils import import_utils

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    sys.modules["deepspeed"] = None
    sys.modules["transformer_engine"] = None
    import_utils._flash_attn_available = False
    import_utils._flash_attn_3_available = False
    import_utils._xformers_available = False

    from diffusers import UnCLIPPipeline
    from huggingface_hub import snapshot_download

    set_precision()
    weights = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = UnCLIPPipeline.from_pretrained(
        weights, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
    )
    for stage in (pipe.super_res_first, pipe.super_res_last):
        stage.register_to_config(sample_size=config["output_size"])
    return pipe.to("mlu:0", torch.float16)


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/karlo_v1_alpha/config.json"
    run_cli(load_pipeline, config, __doc__)

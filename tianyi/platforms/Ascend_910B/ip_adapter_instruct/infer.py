from pathlib import Path
from unittest.mock import patch

import torch
from ip_adapter import pipeline_stable_diffusion_sdxl_extra_cfg as pipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.ip_adapter_instruct.infer import edit, load_pipeline
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu


def cast_decoder_input(module, args):
    # The SDK expects the cast that Diffusers 0.29 applied after the mid-block.
    return (args[0].to(dtype=next(module.parameters()).dtype), *args[1:])


def load_adapter(config):
    adapter = load_pipeline(config, device="npu:0")
    use_exact_geglu(adapter.pipe.unet)
    adapter.pipe.vae.decoder.up_blocks[0].register_forward_pre_hook(cast_decoder_input)
    return adapter


@torch.inference_mode()
def run_edit(adapter, request, sampling):
    stream = Philox(request["seed"], 1)
    with patch.object(pipeline, "randn_tensor", stream.draw):
        edit(adapter, request, sampling)


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = (
        Path(__file__).resolve().parents[3] / "models/ip_adapter_instruct/config.json"
    )
    run_cli(load_adapter, run_edit, config, "Edit an image with IP-Adapter-Instruct.")

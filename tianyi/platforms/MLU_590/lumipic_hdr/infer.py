"""Convert an SDR image to HDR with LumiPic on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    import peft.tuners.lora.model as lora

    from tianyi.models.lumipic_hdr import infer
    from tianyi.platforms.MLU_590.flux2_klein import (
        use_cpu_positions,
        use_fp32_masked_attention,
    )

    use_cpu_positions()
    with (
        patch.object(lora, "is_bnb_available", return_value=False),
        patch.object(lora, "is_bnb_4bit_available", return_value=False),
    ):
        pipe = infer.load_pipeline(config)
    use_fp32_masked_attention(pipe)
    return pipe


def initial_noise(randn, shape, **kwargs):
    native = randn(shape, **kwargs)
    seed = kwargs["generator"].initial_seed()
    values = normal_noise(seed, 0, native.numel())
    return torch.from_numpy(values).reshape(shape).bfloat16().to(native.device)


def edit(pipe, request, sampling):
    from diffusers.pipelines.flux2 import pipeline_flux2_klein as klein

    from tianyi.models.lumipic_hdr import infer

    draw = partial(initial_noise, klein.randn_tensor)
    with patch.object(klein, "randn_tensor", draw):
        infer.edit(pipe, request, sampling)


if __name__ == "__main__":
    prepare_runtime()
    torch.set_num_threads(4)
    config = Path(__file__).resolve().parents[3] / "models/lumipic_hdr/config.json"
    run_cli(load_pipeline, edit, config, __doc__)

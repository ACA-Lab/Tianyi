"""Run Chilled Remix v2 with the A100 KDPM2 ancestral noise sequence."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.schedulers import scheduling_k_dpm_2_ancestral_discrete as kdpm2

from tianyi.models.chilled_remix import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    generator = torch.Generator().manual_seed(seed)
    stream = PhiloxNoise(seed)
    shape = (1, 4, sampling["height"] // 8, sampling["width"] // 8)
    latents = stream(shape, device="npu:0", dtype=torch.float16)

    # The initial latent and each ancestral step advance the same Philox counter.
    def draw(shape, *, generator, device, dtype):
        return stream(shape, device=device, dtype=dtype)

    with patch.object(kdpm2, "randn_tensor", draw):
        return pipe(
            prompt=prompt, latents=latents, generator=generator, **sampling
        ).images[0]


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = Path(infer.__file__).with_name("config.json")
    with fp32_attention():
        run_cli(
            partial(infer.load_pipeline, device="npu:0"),
            config,
            __doc__,
            generate=generate,
        )

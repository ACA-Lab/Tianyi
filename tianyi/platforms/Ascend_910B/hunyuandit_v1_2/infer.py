"""Generate images with HunyuanDiT v1.2 on Ascend 910B."""

from functools import partial
from itertools import count
from pathlib import Path

import torch

from tianyi.models.hunyuandit_v1_2 import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.ddpm_noise import variance_noise
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    device = pipe._execution_device
    rng = torch.Generator(device=device).manual_seed(seed)
    offsets = count()

    def draw(shape, *, generator, device, dtype):
        return sfu_noise(
            shape,
            generator=generator,
            device=device,
            dtype=dtype,
            counter=next(offsets),
        )

    # The initial latent and all 50 DDPM variance draws share one Philox stream.
    size = pipe.default_sample_size
    shape = (1, pipe.transformer.config.in_channels, size, size)
    latents = draw(shape, generator=rng, device=device, dtype=pipe.transformer.dtype)
    with variance_noise(draw):
        return pipe(prompt=prompt, generator=rng, latents=latents, **sampling).images[0]


if __name__ == "__main__":
    use_fp32()
    run_cli(
        partial(infer.load_pipeline, device="npu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )

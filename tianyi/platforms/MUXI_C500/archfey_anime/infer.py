"""Generate images with the Archfey Anime LoRA on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.stable_diffusion_xl import pipeline_stable_diffusion_xl
from diffusers.utils.torch_utils import randn_tensor
from peft.tuners.lora import model as lora

from tianyi.models.archfey_anime import infer
from tianyi.platforms.MUXI_C500._philox import fp16_normal


def draw_noise(shape, generator, device, dtype):
    # Advance the device generator before replacing the unscaled Euler draw.
    offset = generator.get_offset()
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = fp16_normal(generator.initial_seed(), offset, shape)
    return noise.copy_(torch.from_numpy(values))


if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    with patch.object(pipeline_stable_diffusion_xl, "randn_tensor", draw_noise):
        infer.run_cli(
            infer.load_named_adapter,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )

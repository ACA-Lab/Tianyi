"""Generate HunyuanVideo clips with the HeyGen-6 Musubi LoRA on MetaX C500."""

import os
from functools import partial
from pathlib import Path

import torch
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.hunyuan_musubi_heygen_6 import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def initial_noise(shape, *, generator, device, dtype):
    rng = generator[0] if isinstance(generator, list) else generator
    offset = rng.get_offset()
    # Advance the device generator before reconstructing the A100 draw.
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(rng.initial_seed(), noise.numel(), start_offset=offset)
    return noise.copy_(torch.from_numpy(values.astype("float16")).view_as(noise))


def configure(model, adapter):
    from hyvideo.diffusion.pipelines import pipeline_hunyuan_video
    from hyvideo.modules import models

    models.attention = partial(models.attention, mode="torch")
    pipeline_hunyuan_video.randn_tensor = initial_noise
    infer.fuse_musubi(model, adapter)


if __name__ == "__main__":
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    infer.generate_lora_clips(
        Path(infer.__file__).with_name("config.json"), __doc__, configure
    )

"""Generate short clips with VDO Animov 512x on MLU590."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def draw_latents(shape, *, generator, device, dtype):
    from diffusers.utils.torch_utils import randn_tensor

    # DDIM with eta zero draws noise only once per clip.
    native = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    noise, _ = normal_noise(generator.initial_seed(), native.numel())
    return torch.from_numpy(noise.astype("float16")).reshape(shape).to(device)


if __name__ == "__main__":
    sys.modules["flash_attn"] = None
    prepare_runtime()
    torch.set_num_threads(8)
    from diffusers.pipelines.text_to_video_synthesis import pipeline_text_to_video_synth

    from tianyi.models.vdo_animov_512x.infer import load_pipeline

    with patch.object(pipeline_text_to_video_synth, "randn_tensor", draw_latents):
        run_cli(
            load_pipeline,
            Path(__file__).resolve().parents[3] / "models/vdo_animov_512x/config.json",
            save_video=write_rounded_video,
            resident_device="mlu:0",
            generator_device="mlu:0",
        )

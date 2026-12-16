"""Generate 16-frame clips with ModelScope Text-to-Video 1.7B Legacy."""

import math
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import run_cli, write_truncated_video
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/modelscope_text_to_video_legacy/config.json"
)


def draw_latents(shape, *, generator, device, dtype):
    noise, offset = normal_noise(
        generator.initial_seed(), math.prod(shape), generator.get_offset()
    )
    generator.set_offset(offset)
    return torch.from_numpy(noise.astype("float16")).reshape(shape).to(device)


if __name__ == "__main__":
    prepare_runtime()
    torch.set_num_threads(4)
    from diffusers.pipelines.text_to_video_synthesis import pipeline_text_to_video_synth

    from tianyi.models.modelscope_t2v import load_pipeline

    with patch.object(pipeline_text_to_video_synth, "randn_tensor", draw_latents):
        run_cli(
            load_pipeline,
            CONFIG,
            save_video=write_truncated_video,
            offload_device="mlu:0",
            generator_device="mlu:0",
        )

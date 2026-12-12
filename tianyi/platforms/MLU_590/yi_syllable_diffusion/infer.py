"""Generate grayscale Yi syllables with the archived initial noise on MLU590."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import DDPMPipeline
from diffusers.pipelines.ddpm import pipeline_ddpm

from tianyi.models.unconditional_ddpm import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/yi_syllable_diffusion/config.json"
)
IMAGE_SHAPE = (1, 1, 64, 64)


class YiSyllablePipeline(DDPMPipeline):
    def __call__(self, *, generator, **options):
        randn = pipeline_ddpm.randn_tensor

        def draw(shape, **kwargs):
            native = randn(shape, **kwargs)
            if tuple(native.shape) != IMAGE_SHAPE or native.dtype != torch.float32:
                raise ValueError("Yi Syllable Diffusion expects a single FP32 glyph")
            noise = normal_noise(generator.initial_seed(), 0, 64 * 64)
            return torch.from_numpy(noise.reshape(IMAGE_SHAPE)).to(native.device)

        with patch.object(pipeline_ddpm, "randn_tensor", draw):
            return super().__call__(generator=generator, **options)


if __name__ == "__main__":
    torch.set_num_threads(8)
    set_precision()
    with torch.inference_mode():
        run_cli(CONFIG, device="mlu:0", pipeline_class=YiSyllablePipeline)

"""Extract a garment with Virtual Tryoff on MLU590."""

import math
import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def initial_noise(shape, *, generator, device, dtype):
    values, _ = normal_noise(generator.initial_seed(), math.prod(shape))
    # The A100 BF16 draw stores positive zero when the radius vanishes.
    values[values == 0] = 0
    return torch.from_numpy(values).reshape(shape).to(dtype).to(device)


def main():
    sys.modules["apex"] = None
    prepare_runtime()
    from diffusers.pipelines.flux2 import pipeline_flux2_klein

    from tianyi.models.klein_virtual_tryoff import infer
    from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions

    use_cpu_positions()
    pipeline_flux2_klein.randn_tensor = initial_noise
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        partial(infer.edit, generator_device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()

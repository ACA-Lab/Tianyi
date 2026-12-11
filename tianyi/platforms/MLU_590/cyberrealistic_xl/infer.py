"""Generate images with CyberRealistic XL on MLU590."""

import json
import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

MODELS = Path(__file__).resolve().parents[3] / "models"


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    shape = (1, 4, 64, 64)
    values = normal_noise(seed % 2**64, 0, 16_384).astype("<f2").reshape(shape)
    latents = torch.from_numpy(values).to(generator_device)
    return pipe(prompt=prompt, latents=latents, **sampling).images[0]


def main():
    for module in ("deepspeed", "xformers", "transformer_engine", "flash_attn"):
        sys.modules[module] = None

    from tianyi.models.stable_diffusion_xl import BASE_CONFIG, load_pipeline

    set_precision()
    base = json.loads((MODELS / "photomaker_sdxl.json").read_text())
    files = {name: base["files"][name] for name in BASE_CONFIG["allow_patterns"]}
    directory = download_files(base["repo_id"], base["revision"], files)
    run_cli(
        partial(load_pipeline, device="mlu:0", single_file_config=str(directory)),
        MODELS / "cyberrealistic_xl/config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()

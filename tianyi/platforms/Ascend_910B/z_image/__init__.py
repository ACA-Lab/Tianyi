from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    shape = (1, 16, sampling["height"] // 8, sampling["width"] // 8)
    latents = torch.from_numpy(normal_block(seed, shape, 0)).to("npu:0")
    return pipe(prompt=prompt, latents=latents, **sampling).images[0]


def main(name, loader):
    use_fp32()
    config = Path(__file__).resolve().parents[3] / "models" / name / "config.json"

    def load_pipeline(settings):
        return loader(settings, offload=False).to("npu:0")

    with cpu_generator():
        run_cli(load_pipeline, config, "Generate images with Z-Image on Ascend 910B.")

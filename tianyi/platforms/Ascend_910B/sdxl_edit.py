"""Use a single Philox stream for each SDXL editing request."""

from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sd15_edit import sampling_noise
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu


def main(name, loader, edit, *, draws):
    use_fp32()
    torch.set_num_threads(4)
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"

    def load_pipeline(config):
        pipe = loader(config, device="npu:0")
        use_exact_geglu(pipe.unet)
        if getattr(pipe, "controlnet", None) is not None:
            use_exact_geglu(pipe.controlnet)
        return pipe

    def run_edit(pipe, request, sampling):
        stream = Philox(request["seed"], draws)

        def draw(shape, *, device, dtype, **kwargs):
            # The VAE and denoiser can request different precisions.
            return stream.draw(shape, device=device, dtype=torch.float32).to(dtype)

        with sampling_noise(pipe, draw):
            edit(pipe, request, sampling, generator_device="cpu")
        if stream.index != draws:
            raise RuntimeError(f"Expected {draws} noise draws, got {stream.index}")

    run_cli(load_pipeline, run_edit, config, __doc__)

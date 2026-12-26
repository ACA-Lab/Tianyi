"""Run Qwen2VL-Flux variation with sequential encoder offload."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from flux import pipeline_flux_chameleon as pipeline
from flux.transformer_flux import FluxPosEmbed

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen2vl_flux.infer import edit, load_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def variation(model, request, sampling):
    def noise(shape, generator, device, dtype):
        if generator is not None or tuple(shape) != (1, 16, 128, 128):
            raise ValueError("Expected one 1024 × 1024 variation latent")
        values = normal_block(request["seed"], shape, 0, fused_angle=True)
        return torch.from_numpy(values).to(dtype).to(device)

    with patch.object(pipeline, "randn_tensor", noise):
        edit(model, request, sampling)


def main():
    use_fp32()
    config = Path(__file__).resolve().parents[3] / "models/qwen2vl_flux/config.json"
    embed = FluxPosEmbed.forward
    offload = pipeline.FluxPipeline.enable_model_cpu_offload

    def positions(self, ids):
        return tuple(x.to(ids.device) for x in embed(self, ids.cpu()))

    def offload_to_npu(self, gpu_id=None):
        offload(self, gpu_id=gpu_id, device="npu")

    with (
        patch.object(FluxPosEmbed, "forward", positions),
        patch.object(pipeline.FluxPipeline, "enable_model_cpu_offload", offload_to_npu),
    ):
        run_cli(partial(load_pipeline, device="npu:0"), variation, config, __doc__)


if __name__ == "__main__":
    main()

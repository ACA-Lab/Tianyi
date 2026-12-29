"""Run both AnimeGen denoisers with FP8 storage and BF16 computation."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.hooks.layerwise_casting import LayerwiseCastingHook
from diffusers.pipelines.wan import pipeline_wan

from tianyi.models.animegen_t2v import infer
from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.platforms.Ascend_910B.comfy_quantization import fp8_table
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


def expand_weights(hook, module, *args, **kwargs):
    # Keep the original FP8 bytes across calls instead of rounding back from BF16.
    hook.weights = dict(module.named_parameters(recurse=False))
    for name, weight in hook.weights.items():
        table = fp8_table(hook.storage_dtype, hook.compute_dtype, weight.device)
        indices = weight.detach().view(torch.uint8).reshape(-1).int()
        values = table.index_select(0, indices).view(weight.shape)
        setattr(module, name, torch.nn.Parameter(values, requires_grad=False))
    return args, kwargs


def restore_weights(hook, module, output):
    for name, weight in hook.weights.items():
        setattr(module, name, weight)
    del hook.weights
    return output


def main():
    use_fp32()
    with (
        patch.object(LayerwiseCastingHook, "pre_forward", expand_weights),
        patch.object(LayerwiseCastingHook, "post_forward", restore_weights),
        patch.object(pipeline_wan, "randn_tensor", draw_noise),
    ):
        run_cli(
            infer.load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            save_video=write_rounded_video,
            device="npu:0",
            generator_device="cpu",
        )


if __name__ == "__main__":
    main()

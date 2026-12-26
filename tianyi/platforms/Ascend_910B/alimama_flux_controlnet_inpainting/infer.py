import json
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.alimama_flux_controlnet_inpainting.source import fetch_source
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def initial_noise(shape, *, generator, device, dtype):
    values = normal_block(generator.initial_seed(), shape, 0, fused_angle=True)
    return torch.from_numpy(values).to(dtype).to(device)


def main():
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/alimama_flux_controlnet_inpainting/config.json"
    )
    author = fetch_source(**json.loads(config.read_text())["author"])
    sys.path.insert(0, str(author))
    import pipeline_flux_controlnet_inpaint as pipeline
    import transformer_flux

    from tianyi.models.alimama_flux_controlnet_inpainting.infer import (
        edit,
        load_pipeline,
    )

    rope = transformer_flux.rope

    def cpu_rope(pos, dim, theta):
        # The author computes rotary frequencies in FP64.
        return rope(pos.cpu(), dim, theta).to(pos.device)

    with (
        patch.object(transformer_flux, "rope", cpu_rope),
        patch.object(pipeline, "randn_tensor", initial_noise),
    ):
        run_cli(
            partial(load_pipeline, device="npu:0"),
            partial(edit, generator_device="npu:0"),
            config,
            "Edit the full frame with Alimama FLUX ControlNet.",
        )


if __name__ == "__main__":
    main()

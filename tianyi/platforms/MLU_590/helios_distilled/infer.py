"""Generate a video with Helios-Distilled on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import run_cli, write_truncated_video
from tianyi.platforms.MLU_590.helios_distilled.pyramid import attention, project
from tianyi.platforms.MLU_590.helios_pyramid import inference, load_pipeline

CONFIG = Path(__file__).resolve().parents[3] / "models/helios_distilled/config.json"


def load_distilled(config):
    pipe = load_pipeline(config)
    for block in pipe.transformer.blocks:
        layer = block.ffn.net[2]
        layer.forward = partial(project, layer, layer.forward)
    return pipe


def seed_upsampling(row, sampling):
    # Helios draws noise for both upsampling stages on the device.
    torch.mlu.manual_seed_all(row["seed"])
    return {}


if __name__ == "__main__":
    with patch(
        "diffusers.models.transformers.transformer_helios.dispatch_attention_fn",
        attention,
    ):
        run_cli(
            load_distilled,
            CONFIG,
            save_video=write_truncated_video,
            request_inputs=seed_upsampling,
            placement_override="resident",
            resident_device="mlu:0",
            inference_context=inference,
        )

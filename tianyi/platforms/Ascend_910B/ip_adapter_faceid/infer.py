"""Generate a portrait with IP-Adapter FaceID on Ascend 910B."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
from ip_adapter import ip_adapter_faceid

from tianyi.models.image_to_image import run_cli
from tianyi.models.ip_adapter_faceid import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


def cpu_generator(seed, device):
    return torch.Generator(device="cpu").manual_seed(seed)


if __name__ == "__main__":
    use_fp32()
    with (
        TemporaryDirectory() as directory,
        patch.object(ip_adapter_faceid, "get_generator", cpu_generator),
        patch.object(pipeline_stable_diffusion, "randn_tensor", draw_noise),
    ):
        load = partial(
            infer.load_pipeline,
            face_root=Path(directory),
            providers=("CPUExecutionProvider",),
            face_context=-1,
            device="npu:0",
        )
        run_cli(
            load, infer.generate, Path(infer.__file__).with_name("config.json"), __doc__
        )

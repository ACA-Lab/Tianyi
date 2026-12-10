"""Generate images with NVIDIA Qwen-Image-Flash on MLU590."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers.models.transformers import transformer_qwenimage

from tianyi.models.qwen_image_flash.infer import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.qwen_image_rope import install


@torch.no_grad()
def prepare_pipeline(pipe):
    for component in (pipe.vae, pipe.text_encoder, pipe.transformer):
        for parameter in component.parameters():
            parameter.data = parameter.data.clone()


def main():
    torch.set_num_threads(8)
    install(transformer_qwenimage)
    config = Path(__file__).resolve().parents[3] / "models/qwen_image_flash/config.json"
    run_cli(
        partial(load_pipeline, offload_device="mlu", prepare_pipeline=prepare_pipeline),
        config,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()

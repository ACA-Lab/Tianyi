"""Apply FireRed Image Edit 1.0 with its original Qwen 2511 pipeline components."""

from pathlib import Path

import torch
from diffusers import QwenImageEditPlusPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_encoder import load_encoder
from tianyi.models.qwen_edit_lora import edit_rgb


def load_pipeline(config, *, offload_device=None):
    repo, revision = config["repo_id"], config["revision"]
    encoder = load_encoder(repo, subfolder="text_encoder", revision=revision)
    # This release stores its vision token IDs inside the text config.
    for name in (
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
        "vision_token_id",
    ):
        setattr(encoder.config, name, getattr(encoder.config.text_config, name))
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        repo, revision=revision, text_encoder=encoder, torch_dtype=torch.bfloat16
    )
    offload = {} if offload_device is None else {"device": offload_device}
    pipe.enable_sequential_cpu_offload(**offload)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, edit_rgb, Path(__file__).with_name("config.json"), __doc__)

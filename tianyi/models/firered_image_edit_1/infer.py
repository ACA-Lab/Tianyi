"""Apply FireRed Image Edit 1.0 with its original Qwen 2511 pipeline components."""

from pathlib import Path

import torch
from diffusers import QwenImageEditPlusPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_encoder import load_encoder
from tianyi.models.qwen_edit_lora import edit_rgb


def create_pipeline(config, pipeline_class):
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
    return pipeline_class.from_pretrained(
        repo, revision=revision, text_encoder=encoder, torch_dtype=torch.bfloat16
    )


def load_pipeline(config):
    pipe = create_pipeline(config, QwenImageEditPlusPipeline)
    pipe.enable_sequential_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, edit_rgb, Path(__file__).with_name("config.json"), __doc__)

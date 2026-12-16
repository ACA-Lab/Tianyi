"""Generate figurine images with PVC v3."""

from pathlib import Path

import torch
from transformers import CLIPTextModel

from tianyi.models.pvc_v3 import infer
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    checkpoint = config["checkpoint"]
    # Use eager attention so CLIP's causal mask takes effect on C500.
    text_encoder = CLIPTextModel.from_pretrained(
        checkpoint["repo_id"],
        revision=checkpoint["revision"],
        subfolder="text_encoder",
        torch_dtype=torch.float16,
        use_safetensors=False,
        attn_implementation="eager",
    )
    return infer.load_pipeline(config, text_encoder=text_encoder)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        allow_negative_prompt=True,
    )

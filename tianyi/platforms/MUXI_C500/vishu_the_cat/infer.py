"""Generate images with Vishu the Cat on MetaX C500."""

from pathlib import Path

import torch
from transformers import CLIPTextModel

from tianyi.models.text_to_image import run_cli
from tianyi.models.vishu_the_cat import infer


def load_pipeline(config):
    checkpoint = config["checkpoint"]
    text_encoder = CLIPTextModel.from_pretrained(
        checkpoint["repo_id"],
        revision=checkpoint["revision"],
        subfolder="text_encoder",
        torch_dtype=torch.float16,
        use_safetensors=True,
        attn_implementation="eager",
    )
    return infer.load_pipeline(config, text_encoder=text_encoder)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)

"""Edit an image with Qwen Image Edit on MLU590."""

from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    from diffusers import QwenImageEditPipeline

    pipe = QwenImageEditPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    for component in (pipe.vae, pipe.text_encoder, pipe.transformer):
        component.to("mlu:0")
    return pipe


if __name__ == "__main__":
    from tianyi.models.qwen_edit_lora import edit_rgb

    set_precision()
    torch.set_grad_enabled(False)
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, edit_rgb, models / "qwen_image_edit/config.json", __doc__)

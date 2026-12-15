"""Edit an RGB image with Qwen-Image-Edit-Pruning on MetaX C500."""

from pathlib import Path

import torch
from diffusers import QwenImageEditPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_image_edit.infer import edit
from tianyi.platforms.MUXI_C500.qwen_image_flash.infer import prepare_offload

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/qwen_image_edit_pruning/config.json"
)


def load_pipeline(config):
    pipe = QwenImageEditPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    prepare_offload(pipe)
    pipe.enable_sequential_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__)

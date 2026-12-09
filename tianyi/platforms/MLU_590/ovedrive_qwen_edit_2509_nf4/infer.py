"""Edit an RGB image with Ovedrive's Qwen-Image-Edit-2509 NF4 checkpoint."""

from pathlib import Path

import torch
from diffusers import QwenImageEditPlusPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.platforms.MLU_590.bnb_nf4 import install

MODEL = Path(__file__).resolve().parents[3] / "models/ovedrive_qwen_edit_2509_nf4"


def load_pipeline(config):
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    install()
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    pipe.enable_model_cpu_offload(device="mlu")
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, edit_rgb, MODEL / "config.json", __doc__)

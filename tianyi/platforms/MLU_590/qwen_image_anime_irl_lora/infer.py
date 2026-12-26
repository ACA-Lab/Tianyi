"""Generate images with Qwen-Image and the Anime IRL LoRA on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import QwenImagePipeline
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/qwen_image_anime_irl_lora/config.json"
)


def load_pipeline(config):
    pipe = QwenImagePipeline.from_pretrained(
        download_files(**config["base"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    weight = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(weight.parent), weight_name=weight.name, adapter_name="anime_irl"
    )
    pipe.set_adapters(["anime_irl"], adapter_weights=[1.0])
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)

"""Generate an image using a Krea 2 style reference."""

from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(
    config,
    *,
    base=None,
    pipeline_source="/opt/tianyi/krea2-edit/outfit/pipeline.py",
    device=None,
):
    torch.set_num_threads(4)
    base = base or snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "transformer/*",
            "vae/*",
        ],
    )
    pipe = DiffusionPipeline.from_pretrained(
        base,
        custom_pipeline=pipeline_source,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=True,
    )
    pipe.vl_processor_id = str(download_files(**config["processor"]))
    pipe.load_lora_weights(hf_hub_download(**config["adapter"]))
    pipe.enable_model_cpu_offload(device=device)
    return pipe


def generate(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        reference = source.convert("RGB")
    sample_image(pipe, request, sampling, reference, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)

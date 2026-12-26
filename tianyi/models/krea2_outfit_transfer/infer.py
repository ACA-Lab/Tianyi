"""Transfer the garment in the second image to the person in the first."""

import tempfile
from functools import partial
from pathlib import Path

import torch
from diffusers import AutoencoderKLQwenImage, DiffusionPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.constants import HF_HUB_OFFLINE
from transformers import Qwen2Tokenizer

from tianyi.models.image_to_image import run_cli
from tianyi.models.krea2_outfit_transfer.slow_tokenizer import export_tokenizer
from tianyi.models.modelscope_files import download_files
from tianyi.models.qwen_edit_lora import edit_rgb_pair


def load_pipeline(config, device=None, *, base=None):
    torch.set_num_threads(4)
    if base is None:
        base = snapshot_download(
            **config["base"],
            local_files_only=HF_HUB_OFFLINE,
            allow_patterns=[
                "model_index.json",
                "scheduler/*",
                "text_encoder/*",
                "transformer/*",
                "tokenizer/tokenizer*.json",
                "vae/config.json",
            ],
        )
    base = Path(base)
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        export_tokenizer(base / "tokenizer", cache)
        tokenizer = Qwen2Tokenizer.from_pretrained(cache, local_files_only=True)
        # The run paired Krea's VAE config with the original Qwen-Image weights.
        (cache / "config.json").symlink_to(base / "vae/config.json")
        (cache / "diffusion_pytorch_model.safetensors").symlink_to(
            hf_hub_download(**config["vae_weights"], local_files_only=HF_HUB_OFFLINE)
        )
        vae = AutoencoderKLQwenImage.from_pretrained(
            cache, local_files_only=True, torch_dtype=torch.bfloat16
        )
    pipe = DiffusionPipeline.from_pretrained(
        base,
        custom_pipeline="/opt/tianyi/krea2-edit/outfit/pipeline.py",
        torch_dtype=torch.bfloat16,
        tokenizer=tokenizer,
        vae=vae,
        local_files_only=True,
        trust_remote_code=True,
    )
    pipe.vl_processor_id = str(download_files(**config["processor"]))
    pipe.load_lora_weights(
        hf_hub_download(**config["adapter"], local_files_only=HF_HUB_OFFLINE)
    )
    pipe.enable_model_cpu_offload(device=device)
    return pipe


def edit(pipe, request, sampling):
    prompt = "edit, outfit, clothes " + request["prompt"]
    edit_rgb_pair(pipe, {**request, "prompt": prompt}, sampling)


def main(device=None):
    run_cli(
        partial(load_pipeline, device=device),
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )


if __name__ == "__main__":
    main()

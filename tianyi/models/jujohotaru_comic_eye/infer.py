"""Generate images with the JujoHotaru Comic 1 eye LoRA on SD 1.5."""

from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    base = download_files(**config["base"])
    vae = Float32Decoder.from_pretrained(
        base, subfolder="vae", torch_dtype=torch.float16, local_files_only=True
    )
    pipe = StableDiffusionPipeline.from_pretrained(
        base,
        vae=vae,
        torch_dtype=torch.float16,
        use_safetensors=True,
        safety_checker=None,
        requires_safety_checker=False,
        local_files_only=True,
    )
    weight = hf_hub_download(**config["lora"])
    pipe.load_lora_weights(
        str(Path(weight).parent),
        weight_name=Path(weight).name,
        adapter_name="hotaru_comic1",
    )
    pipe.set_adapters(["hotaru_comic1"], adapter_weights=[1.0])
    pipe.to(device)
    pipe.vae.float()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)

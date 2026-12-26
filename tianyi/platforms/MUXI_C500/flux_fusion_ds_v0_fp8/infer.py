"""Generate an image with FLUX Fusion DS on MetaX C500."""

import json
from pathlib import Path

import torch
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
)
from huggingface_hub import hf_hub_download
from transformers import T5EncoderModel
from transformers.models.clip.modeling_clip import CLIPAttention

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    bases = json.loads(
        (Path(__file__).parents[3] / "models/lora_bases.json").read_text()
    )
    base = bases["flux_1_dev"]["checkpoint"]
    files = {
        name: digest
        for name, digest in base["files"].items()
        if name.startswith("text_encoder_2/")
        or not name.endswith((".safetensors", ".index.json"))
    }
    source = download_files(base["repo_id"], base["revision"], files)
    checkpoint = hf_hub_download(**config["checkpoint"])
    options = {
        "config": str(source),
        "torch_dtype": torch.float16,
        "local_files_only": True,
    }
    transformer = FluxTransformer2DModel.from_single_file(
        checkpoint, subfolder="transformer", guidance_embeds=False, **options
    )
    vae = Float32Decoder.from_single_file(checkpoint, subfolder="vae", **options)
    # T5 keeps some output projections in FP32 when loaded with torch_dtype alone.
    t5 = T5EncoderModel.from_pretrained(
        source,
        subfolder="text_encoder_2",
        torch_dtype=torch.float16,
        local_files_only=True,
    ).half()
    pipe = FluxPipeline.from_single_file(
        checkpoint, transformer=transformer, text_encoder_2=t5, vae=vae, **options
    )
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(**config["scheduler"])
    pipe.vae.float()
    for layer in pipe.text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = CLIPAttention.forward.__get__(attention)
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)

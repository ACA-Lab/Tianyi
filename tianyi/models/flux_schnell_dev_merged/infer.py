"""Generate images with the FLUX.1 Schnell–Dev merged checkpoint."""

import json
from pathlib import Path

import torch
from diffusers import FluxTransformer2DModel
from huggingface_hub import hf_hub_download
from transformers import T5Tokenizer

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.flux_multi_gpu import MultiGPUFluxPipeline, place_pipeline
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, text_encoder_device="cuda:1"):
    bases = json.loads(
        (Path(__file__).resolve().parents[1] / "lora_bases.json").read_text()
    )
    base = bases["flux_1_dev"]["checkpoint"]
    files = {
        name: digest
        for name, digest in base["files"].items()
        if not name.startswith("transformer/") or name == "transformer/config.json"
    }
    source = download_files(base["repo_id"], base["revision"], files)
    weights = hf_hub_download(**config["transformer"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    transformer = FluxTransformer2DModel.from_single_file(
        weights, config=str(source), subfolder="transformer", **options
    )
    vae = Float32Decoder.from_pretrained(source, subfolder="vae", **options)
    tokenizer = T5Tokenizer.from_pretrained(
        Path(source) / "tokenizer_2", local_files_only=True
    )
    pipe = MultiGPUFluxPipeline.from_pretrained(
        source, transformer=transformer, vae=vae, tokenizer_2=None, **options
    )
    pipe.tokenizer_2 = tokenizer
    vae.float()
    return place_pipeline(
        pipe,
        (
            (pipe.text_encoder, text_encoder_device),
            (pipe.text_encoder_2, text_encoder_device),
        ),
        config["scheduler"],
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)

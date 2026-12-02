"""Run HighRiseMixV2 on a CUDA GPU."""

from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from huggingface_hub import hf_hub_download
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.text_to_image import generate_image as generate_image
from tianyi.models.text_to_image import run_cli


def download_component(repo, folder, filenames):
    for filename in filenames:
        path = hf_hub_download(**repo, subfolder=folder, filename=filename)
    return Path(path).parent


def load_pipeline(config, device="cuda:0"):
    checkpoint = hf_hub_download(**config["checkpoint"])
    original_config = hf_hub_download(**config["original_config"])
    encoder = download_component(
        config["clip"], "text_encoder", ["config.json", "model.safetensors"]
    )
    tokens = download_component(
        config["clip"],
        "tokenizer",
        [
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ],
    )
    text_encoder = CLIPTextModel.from_pretrained(
        encoder, torch_dtype=torch.float16, local_files_only=True
    )
    tokenizer = CLIPTokenizer.from_pretrained(tokens, local_files_only=True)
    return StableDiffusionPipeline.from_single_file(
        checkpoint,
        original_config_file=original_config,
        # Use the pinned YAML even if other pipeline configs are cached elsewhere on this machine.
        cache_dir=Path(original_config).parent,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        torch_dtype=torch.float16,
        local_files_only=True,
        safety_checker=None,
        feature_extractor=None,
    ).to(device)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()

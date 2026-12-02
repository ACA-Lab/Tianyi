"""Run LiveArcaMix on a CUDA GPU."""

from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from diffusers.loaders.single_file_utils import (
    create_diffusers_clip_model_from_ldm,
    load_single_file_checkpoint,
)
from huggingface_hub import hf_hub_download
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.text_to_image import download_component, run_cli


def load_pipeline(config, device="cuda:0"):
    checkpoint = hf_hub_download(**config["checkpoint"])
    original_config = hf_hub_download(**config["original_config"])
    encoder_config = hf_hub_download(
        **config["clip"], subfolder="text_encoder", filename="config.json"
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
    tokenizer = CLIPTokenizer.from_pretrained(tokens, local_files_only=True)
    # The training checkpoint contains NumPy scalar metadata alongside the weights.
    scalar_types = [
        np.core.multiarray.scalar,
        np.dtype,
        type(np.dtype("float64")),
        type(np.dtype("int64")),
    ]
    with torch.serialization.safe_globals(scalar_types):
        state = load_single_file_checkpoint(checkpoint, local_files_only=True)
        text_encoder = create_diffusers_clip_model_from_ldm(
            CLIPTextModel,
            state,
            config=str(Path(encoder_config).parent),
            torch_dtype=torch.float16,
            local_files_only=True,
        )
        del state
        pipe = StableDiffusionPipeline.from_single_file(
            checkpoint,
            original_config=original_config,
            cache_dir=Path(original_config).parent,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            torch_dtype=torch.float16,
            local_files_only=True,
            safety_checker=None,
            feature_extractor=None,
        )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    return pipe.to(device)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()

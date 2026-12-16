"""Run Dreambox Mix with the CLIP weights from its O-fp16 checkpoint."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler, StableDiffusionPipeline
from diffusers.loaders.single_file_utils import create_diffusers_clip_model_from_ldm
from huggingface_hub import hf_hub_download
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.stable_diffusion import sd15_config_directory
from tianyi.models.text_to_image import download_component, run_cli


def load_text_encoder(checkpoint, clip):
    config = download_component(clip, "text_encoder", ["config.json"])
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = weights.get("state_dict", weights)
    return create_diffusers_clip_model_from_ldm(
        CLIPTextModel,
        {
            k: v
            for k, v in state.items()
            if k.startswith("cond_stage_model.transformer.")
        },
        config=str(config),
        subfolder="",
        torch_dtype=torch.float16,
        local_files_only=True,
    )


def load_pipeline(config, device="cuda:0"):
    torch.set_num_threads(4)
    checkpoint = hf_hub_download(**config["checkpoint"])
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
    pipe = StableDiffusionPipeline.from_single_file(
        checkpoint,
        config=sd15_config_directory(),
        original_config_file=hf_hub_download(**config["original_config"]),
        text_encoder=load_text_encoder(checkpoint, config["clip"]),
        tokenizer=CLIPTokenizer.from_pretrained(tokens, local_files_only=True),
        scheduler=PNDMScheduler.from_config(config["scheduler"]),
        torch_dtype=torch.float16,
        safety_checker=None,
        feature_extractor=None,
        local_files_only=True,
    )
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)

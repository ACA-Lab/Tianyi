"""Run SDXL Anime V5.2 on a CUDA GPU."""

from pathlib import Path

import torch
from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from tianyi.models.stable_diffusion_xl import BASE_CONFIG
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    torch.set_num_threads(4)
    base = Path(snapshot_download(**BASE_CONFIG))
    weights = hf_hub_download(**config["checkpoint"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    pipe = StableDiffusionXLPipeline.from_single_file(
        weights,
        config=str(base),
        use_safetensors=True,
        text_encoder=CLIPTextModel.from_pretrained(base / "text_encoder", **options),
        text_encoder_2=CLIPTextModelWithProjection.from_pretrained(
            base / "text_encoder_2", **options
        ),
        tokenizer=CLIPTokenizer.from_pretrained(
            base / "tokenizer", local_files_only=True
        ),
        tokenizer_2=CLIPTokenizer.from_pretrained(
            base / "tokenizer_2", local_files_only=True
        ),
        **options,
    ).to(device)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()

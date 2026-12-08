"""Edit a source image with the SD 1.5 LCM-LoRA adapter."""

from functools import partial
from pathlib import Path

import torch
from diffusers import LCMScheduler, StableDiffusionImg2ImgPipeline
from huggingface_hub import snapshot_download
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.image_to_image import run_cli
from tianyi.models.lcm_img2img import edit
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, device="cuda:0"):
    base = download_files(**config["checkpoint"])
    architecture = snapshot_download(
        **config["pipeline_config"],
        allow_patterns=[
            "model_index.json",
            "*/config.json",
            "scheduler/scheduler_config.json",
        ],
    )
    clip = config["clip"]
    encoder = CLIPTextModel.from_pretrained(
        clip["repo_id"], revision=clip["revision"], torch_dtype=torch.float16
    )
    tokenizer = CLIPTokenizer.from_pretrained(
        clip["repo_id"], revision=clip["revision"]
    )
    pipe = StableDiffusionImg2ImgPipeline.from_single_file(
        str(base / "v1-5-pruned-emaonly.safetensors"),
        config=architecture,
        original_config_file=str(base / "v1-inference.yaml"),
        torch_dtype=torch.float16,
        text_encoder=encoder,
        tokenizer=tokenizer,
        safety_checker=None,
        feature_extractor=None,
        local_files_only=True,
    ).to(device)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    lora = config["lora"]
    pipe.load_lora_weights(
        lora["repo_id"], revision=lora["revision"], weight_name=lora["weight_name"]
    )
    pipe.fuse_lora()
    return pipe


def main(device="cuda:0"):
    run_cli(
        partial(load_pipeline, device=device),
        partial(edit, size=512, generator_device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()

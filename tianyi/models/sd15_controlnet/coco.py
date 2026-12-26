"""Run the SD 1.5 single-file pipeline used in COCO condition evaluations."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    UniPCMultistepScheduler,
)
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device="cuda:0", scheduler_class=UniPCMultistepScheduler):
    if "cpu_threads" in config:
        torch.set_num_threads(config["cpu_threads"])
    source = json.loads(Path(__file__).with_name("base.json").read_text())
    base = download_files(**source["base"])
    metadata = (
        snapshot_download(**source["config"])
        if config.get("use_base_pipeline_config")
        else None
    )
    clip = download_files(
        **json.loads(Path(__file__).with_name("coco_clip.json").read_text())
    )
    control = ControlNetModel.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        variant=config.get("variant"),
        torch_dtype=torch.float16,
    )
    text = CLIPTextModel.from_pretrained(
        clip / "text_encoder", torch_dtype=torch.float16
    )
    tokenizer = CLIPTokenizer.from_pretrained(clip / "tokenizer")
    # The original offline load inferred the SD 1.5 components from the CompVis YAML.
    with TemporaryDirectory() as config_cache:
        pipeline = StableDiffusionControlNetPipeline.from_single_file(
            str(base / "v1-5-pruned-emaonly.safetensors"),
            original_config_file=str(base / "v1-inference.yaml"),
            controlnet=control,
            text_encoder=text,
            tokenizer=tokenizer,
            safety_checker=None,
            feature_extractor=None,
            torch_dtype=torch.float16,
            cache_dir=config_cache,
            config=metadata,
            local_files_only=True,
        ).to(device)
    pipeline.scheduler = scheduler_class.from_config(pipeline.scheduler.config)
    return pipeline


def generate(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as source:
        condition = source.convert("RGB").resize((512, 512), Image.Resampling.NEAREST)
    sample_image(pipe, request, sampling, condition, generator_device=generator_device)

"""Run HiDream O1’s native image sampler from one prompt or JSONL requests."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from models.pipeline import DEFAULT_TIMESTEPS, generate_image
from models.qwen3_vl_transformers import Qwen3VLForConditionalGeneration
from PIL import Image
from transformers import AutoProcessor

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests


@torch.inference_mode()
def run(
    config_path,
    description,
    *,
    editing=False,
    resize_output=False,
    device="cuda",
    fp8_cast=None,
):
    requests = read_requests(description, image_conditioned=editing)
    config = json.loads(config_path.read_text())
    if config["fp8_checkpoint"]:
        torch.set_num_threads(8)
    source = config["checkpoint"]
    if "hf_revision" in source:
        checkpoint = snapshot_download(
            source["repo_id"],
            revision=source["hf_revision"],
            allow_patterns=list(source["files"]),
        )
    else:
        checkpoint = download_files(**source)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, device_map=device, local_files_only=True
    ).eval()
    if config["fp8_checkpoint"]:
        if fp8_cast is not None:
            fp8_cast(model)
        model.to(dtype=torch.bfloat16)
    tokenizer = getattr(processor, "tokenizer", processor)
    for name in ("boi_token", "bor_token", "eor_token", "bot_token", "tms_token"):
        setattr(tokenizer, name, f"<|{name}|>")

    sampling = config["sampling"]
    timesteps = DEFAULT_TIMESTEPS if sampling["scheduler_name"] == "flash" else None
    for request in requests:
        image = generate_image(
            model=model,
            processor=processor,
            prompt=request["prompt"],
            ref_image_paths=[str(request["image"])] if editing else [],
            seed=request["seed"],
            timesteps_list=timesteps,
            **sampling,
        )
        if resize_output:
            image = image.resize(
                (sampling["width"], sampling["height"]), Image.Resampling.LANCZOS
            )
        elif "output_size" in config:
            image = image.resize(tuple(config["output_size"]), Image.Resampling.LANCZOS)
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)

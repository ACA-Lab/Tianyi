"""Restore OneReward Fill components and edit the entire image with the author pipeline."""

from pathlib import Path

import torch
from diffusers import FluxTransformer2DModel
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.constants import HF_HUB_OFFLINE
from PIL import Image
from src.pipeline_flux_fill_with_cfg import FluxFillCFGPipeline


def load_pipeline(config, device=None):
    base = snapshot_download(
        **config["base"],
        local_files_only=HF_HUB_OFFLINE,
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder*/*",
            "tokenizer*/*",
            "transformer/config.json",
            "vae/*",
        ],
    )
    checkpoint = config["transformer"]
    if "filename" in checkpoint:
        # The FP8 release is a single transformer saved in the original FLUX layout.
        weight = hf_hub_download(**checkpoint, local_files_only=HF_HUB_OFFLINE)
        transformer = FluxTransformer2DModel.from_single_file(
            weight,
            config=base,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
    else:
        transformer = FluxTransformer2DModel.from_pretrained(
            checkpoint["repo_id"],
            revision=checkpoint["revision"],
            subfolder=checkpoint["subfolder"],
            torch_dtype=torch.bfloat16,
            local_files_only=HF_HUB_OFFLINE,
        )
    pipe = FluxFillCFGPipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16
    )
    pipe.enable_model_cpu_offload(device=device)
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    mask = Image.new("L", image.size, 255)
    edited = pipe(
        prompt=request["prompt"],
        image=image,
        mask_image=mask,
        generator=torch.Generator("cpu").manual_seed(request["seed"]),
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    edited.save(output)

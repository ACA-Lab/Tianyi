"""Load ChronoEdit and select the final RGB frame used by the edit benchmark."""

from pathlib import Path

import torch
from diffusers import (
    AutoencoderKLWan,
    ChronoEditPipeline,
    ChronoEditTransformer3DModel,
    UniPCMultistepScheduler,
)
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from transformers import CLIPVisionModel


def load_pipeline(config, *, device="cuda", prepare=None):
    base = snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "image_encoder/*",
            "image_processor/*",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "transformer/*",
            "vae/*",
        ],
    )
    transformer = ChronoEditTransformer3DModel.from_pretrained(
        base, subfolder="transformer", torch_dtype=torch.bfloat16
    )
    encoder = CLIPVisionModel.from_pretrained(
        base, subfolder="image_encoder", torch_dtype=torch.float32
    )
    vae = AutoencoderKLWan.from_pretrained(
        base, subfolder="vae", torch_dtype=torch.bfloat16
    )
    pipe = ChronoEditPipeline.from_pretrained(
        base,
        transformer=transformer,
        image_encoder=encoder,
        vae=vae,
        torch_dtype=torch.bfloat16,
    )
    if "lora" in config:
        weight = Path(hf_hub_download(**config["lora"]))
        pipe.load_lora_weights(
            str(weight.parent), weight_name=weight.name, adapter_name="upscale"
        )
        pipe.fuse_lora(adapter_names=["upscale"], lora_scale=1.0, safe_fusing=True)
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=5.0
    )
    if prepare is not None:
        prepare(pipe)
    pipe.enable_model_cpu_offload(device=device)
    pipe.vae.enable_tiling()
    return pipe


@torch.inference_mode()
def edit_frame(pipe, request, sampling, *, input_size, device="cuda:0"):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB").resize(input_size, Image.Resampling.LANCZOS)
    frames = pipe(
        image=image,
        prompt=request["prompt"],
        generator=torch.Generator(device).manual_seed(request["seed"]),
        **sampling,
    ).frames[0]
    pixels = (frames[-1] * 255).clip(0, 255).astype("uint8")
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(output)

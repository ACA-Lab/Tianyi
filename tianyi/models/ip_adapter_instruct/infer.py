"""Edit an image with the SDXL IP-Adapter-Instruct SDK."""

from pathlib import Path

import torch
from diffusers import DDIMScheduler
from huggingface_hub import hf_hub_download, snapshot_download
from ip_adapter.ip_adapter_instruct import IPAdapterInstructSDXL
from ip_adapter.pipeline_stable_diffusion_sdxl_extra_cfg import (
    StableDiffusionXLPipelineExtraCFG,
)
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    base = snapshot_download(**config["base"])
    encoder = snapshot_download(**config["image_encoder"])
    checkpoint = hf_hub_download(**config["adapter"])
    pipe = StableDiffusionXLPipelineExtraCFG.from_pretrained(
        base,
        scheduler=DDIMScheduler(**config["scheduler"]),
        torch_dtype=torch.float16,
        feature_extractor=None,
        safety_checker=None,
        local_files_only=True,
    )
    return IPAdapterInstructSDXL(
        pipe, encoder, checkpoint, device, dtypein=torch.float16, num_tokens=16
    )


def edit(adapter, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    # Pass the edit instruction as the query. The SDK supplies its target caption.
    result = adapter.generate(
        pil_image=image, query=request["prompt"], seed=request["seed"], **sampling
    )[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)

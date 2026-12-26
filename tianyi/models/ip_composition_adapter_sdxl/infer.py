"""Generate images from text and a composition reference with SDXL."""

import json
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device="cuda"):
    torch.set_num_threads(8)
    bases = Path(__file__).resolve().parents[1] / "lora_bases.json"
    base = download_files(
        **json.loads(bases.read_text())["sdxl_base_1_0"]["checkpoint"]
    )
    encoder = config["encoder"]
    hf_hub_download(**encoder, filename="config.json")
    encoder_dir = Path(hf_hub_download(**encoder, filename="model.safetensors")).parent
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        encoder_dir, local_files_only=True, torch_dtype=torch.float32
    )
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.float32,
        image_encoder=image_encoder,
        feature_extractor=CLIPImageProcessor(),
        add_watermarker=False,
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_ip_adapter(
        str(adapter.parent),
        subfolder="",
        weight_name=adapter.name,
        image_encoder_folder=None,
        low_cpu_mem_usage=False,
    )
    pipe.set_ip_adapter_scale(config["adapter_scale"])
    return pipe.to(device)


@torch.inference_mode()
def generate(pipe, request, sampling, *, device="cuda"):
    with Image.open(request["image"]) as source:
        image = pipe(
            prompt=request["prompt"],
            ip_adapter_image=source.convert("RGB"),
            generator=torch.Generator(device).manual_seed(request["seed"]),
            **sampling,
        ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)

"""Generate images with the InstantX FLUX IP-Adapter and a style reference."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from infer_flux_ipa_siglip import IPAdapter, resize_img
from PIL import Image
from pipeline_flux_ipa import FluxPipeline
from transformer_flux import FluxTransformer2DModel

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def open_reference(path):
    with Image.open(path) as source:
        return resize_img(source.convert("RGB"))


def load_pipeline(config, *, device="cuda"):
    torch.set_num_threads(4)
    base = download_files(**config["base"])
    transformer = FluxTransformer2DModel.from_pretrained(
        base, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe = FluxPipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    adapter = IPAdapter(
        pipe,
        snapshot_download(**config["siglip"]),
        hf_hub_download(**config["adapter"]),
        device=device,
        num_tokens=config["num_tokens"],
    )
    reference = open_reference(hf_hub_download(**config["reference"]))
    return adapter, reference


def generate(model, request, sampling):
    adapter, reference = model
    if request.get("image"):
        reference = open_reference(request["image"])
    image = adapter.generate(
        pil_image=reference, prompt=request["prompt"], seed=request["seed"], **sampling
    )[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)

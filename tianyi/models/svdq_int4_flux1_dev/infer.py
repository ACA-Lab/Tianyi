"""Generate images with SVDQuant INT4 FLUX.1-dev."""

from pathlib import Path

import torch
from diffusers import FluxPipeline
from huggingface_hub import snapshot_download
from nunchaku import NunchakuFluxTransformer2dModel

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    source = snapshot_download(**config["quantized_transformer"])
    transformer = NunchakuFluxTransformer2dModel.from_pretrained(source, device="cuda")
    base = download_files(**config["base"])
    pipe = FluxPipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    return pipe.to("cuda")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)

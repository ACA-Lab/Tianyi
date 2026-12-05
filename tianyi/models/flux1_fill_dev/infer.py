"""Use the original FLUX.1 Fill single-file transformer for full-frame edits."""

from functools import partial
from pathlib import Path

import torch
from diffusers import FluxFillPipeline, FluxTransformer2DModel
from huggingface_hub import hf_hub_download

from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, offload_device=None):
    repo = config["repo_id"]
    revision = config["revision"]
    path = hf_hub_download(repo, config["weight_name"], revision=revision)
    transformer = FluxTransformer2DModel.from_single_file(
        path,
        config=repo,
        config_revision=revision,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
    )
    pipe = FluxFillPipeline.from_pretrained(
        repo, revision=revision, transformer=transformer, torch_dtype=torch.bfloat16
    )
    offload = {"device": offload_device} if offload_device is not None else {}
    pipe.enable_model_cpu_offload(**offload)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit_full_frame, generator_device="cpu", mask_mode="RGB"),
        Path(__file__).with_name("config.json"),
        __doc__,
    )

"""Generate images with Z-Image-Turbo-Art."""

import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import ZImagePipeline, ZImageTransformer2DModel
from diffusers.loaders.single_file_utils import (
    convert_z_image_transformer_checkpoint_to_diffusers,
)
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda", threads=8):
    torch.set_num_threads(threads)
    base = Path(snapshot_download(**config["base"]))
    source = hf_hub_download(**config["transformer"])
    state = convert_z_image_transformer_checkpoint_to_diffusers(load_file(source))
    with init_empty_weights():
        transformer = ZImageTransformer2DModel.from_config(
            json.loads((base / "transformer/config.json").read_text())
        )
    transformer.load_state_dict(state, strict=True, assign=True)
    transformer.eval()
    pipe = ZImagePipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)

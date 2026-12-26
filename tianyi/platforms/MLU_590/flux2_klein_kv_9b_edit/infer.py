"""Run FLUX.2 Klein KV 9B on one MLU590."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import Flux2KleinKVPipeline
from diffusers.models.transformers import transformer_flux2

from tianyi.models.flux2_klein.model import edit
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.flux_rope import rotary_tables
from tianyi.platforms.MLU_590.precision import set_precision


def load_model(config):
    set_precision()
    transformer_flux2.get_1d_rotary_pos_embed = rotary_tables
    return Flux2KleinKVPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    ).to("mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_model,
        partial(edit, image_list=False, generator_device="mlu:0"),
        models / "flux2_klein_kv_9b_edit" / "config.json",
        __doc__,
    )

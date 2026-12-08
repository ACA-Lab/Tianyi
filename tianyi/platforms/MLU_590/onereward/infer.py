"""Run the BF16 OneReward Fill model on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/onereward/config.json"


def use_mlu_rotary_tables():
    from diffusers.models import embeddings
    from diffusers.models.transformers import transformer_flux

    rotary_table = embeddings.get_1d_rotary_pos_embed

    def on_device(dim, positions, *args, **options):
        if (
            not isinstance(positions, torch.Tensor)
            or positions.device.type != "mlu"
            or options.get("freqs_dtype") != torch.float64
        ):
            return rotary_table(dim, positions, *args, **options)

        tables = rotary_table(dim, positions.cpu(), *args, **options)
        if isinstance(tables, tuple):
            return tuple(table.to(positions.device) for table in tables)
        return tables.to(positions.device)

    embeddings.get_1d_rotary_pos_embed = on_device
    transformer_flux.get_1d_rotary_pos_embed = on_device


def main():
    for package in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[package] = None
    from tianyi.models.image_to_image import run_cli
    from tianyi.models.onereward_fill import edit, load_pipeline

    torch.mlu.set_device(0)
    set_precision()
    use_mlu_rotary_tables()
    run_cli(partial(load_pipeline, device="mlu:0"), edit, CONFIG, __doc__)


if __name__ == "__main__":
    main()

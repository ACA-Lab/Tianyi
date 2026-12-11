"""Generate images with CoMPaSS-FLUX.1 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/compass_flux_1/config.json"


def load_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine", "bitsandbytes"):
        sys.modules[module] = None

    from tianyi.models.diffusion_lora import load_pipeline as load_lora
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    return load_lora(config, device="mlu:0", prepare_pipeline=prepare_pipeline)


def prepare_pipeline(pipe):
    embedding = pipe.transformer.pos_embed
    original_positions = embedding.forward

    def cpu_positions(ids):
        return tuple(table.to(ids.device) for table in original_positions(ids.cpu()))

    embedding.forward = cpu_positions


if __name__ == "__main__":
    run_cli(
        load_pipeline, CONFIG, __doc__, sampling_overrides={"generator_device": "mlu:0"}
    )

"""Generate images with Cine Aesthetic on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/mgwr_cine_aesthetic/config.json"


def prepare_pipeline(pipe):
    # Diffusers re-enables model offload after loading the adapter.
    pipe.enable_model_cpu_offload = partial(
        pipe.enable_model_cpu_offload, device="mlu:0"
    )


def load_model(config):
    for module in ("deepspeed", "xformers", "transformer_engine", "bitsandbytes"):
        sys.modules[module] = None

    from tianyi.models.diffusion_lora import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    pipe = load_pipeline(config, device="mlu:0", prepare_pipeline=prepare_pipeline)
    pipe.set_adapters(
        pipe.get_active_adapters(), adapter_weights=[config["adapter_scale"]]
    )
    return pipe


if __name__ == "__main__":
    run_cli(
        load_model, CONFIG, __doc__, sampling_overrides={"generator_device": "mlu:0"}
    )

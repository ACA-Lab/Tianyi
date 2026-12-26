"""Generate portraits with the FLUX President Yoon LoRA on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_philox import load_pipeline

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/openfree_flux_president_yoon/config.json"
)


def prepare_pipeline(pipe):
    # Keep the offload target on the MLU when the LoRA loader reinstalls the hooks.
    pipe.enable_model_cpu_offload = partial(
        pipe.enable_model_cpu_offload, device="mlu:0"
    )


if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, prepare_pipeline=prepare_pipeline),
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )

"""Generate images with the AWPortraitCN2 FLUX LoRA on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_philox import load_pipeline

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/shakker_awportrait_cn2/config.json"
)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )

"""Run the White Background LoRA on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_fused import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.flux_lora_fp16 import load_pipeline as load_flux

    return load_flux(config, device="mlu:0")


if __name__ == "__main__":
    from tianyi.models.flux_white_background_author.infer import generate

    model = Path(__file__).resolve().parents[3] / "models/flux_white_background_author"
    run_cli(load_pipeline, model / "config.json", __doc__, generate=generate)

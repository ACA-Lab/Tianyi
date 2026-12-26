"""Run FHDR FLUX on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_fused import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.flux_checkpoint import load_pipeline as load_flux

    return load_flux(config, device="mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "fhdr_flux" / "config.json", __doc__)

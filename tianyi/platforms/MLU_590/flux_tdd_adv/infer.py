"""Generate images with FLUX TDD-ADV on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_fused import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.flux_tdd_adv.infer import load_pipeline as load_tdd

    return load_tdd(config)


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/flux_tdd_adv"
    run_cli(load_pipeline, model / "config.json", __doc__)

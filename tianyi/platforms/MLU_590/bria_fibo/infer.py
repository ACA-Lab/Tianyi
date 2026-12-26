"""Generate FIBO images on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/bria_fibo/config.json"


def load_pipeline(config):
    from tianyi.models.bria_fibo.infer import load_pipeline as load_fibo_pipeline

    set_precision()
    return load_fibo_pipeline(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline, CONFIG, __doc__, sampling_overrides={"generator_device": "mlu:0"}
    )

"""Generate images with FLUX.2-klein-4B and the Ponpoke encoder on MLU590."""

import warnings
from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.ponpoke_flux2_klein_4b_text_encoder.infer import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions


def main():
    warnings.filterwarnings("error", message=r"(?i).*(fallback|fall back).*cpu.*")
    use_cpu_positions()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/ponpoke_flux2_klein_4b_text_encoder/config.json"
    )
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        config,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()

"""Generate SANA-Video 2B 480p clips on MLU590."""

import sys
import warnings
from pathlib import Path

from tianyi.models.video_diffusion import run_cli


def main():
    for optional in ("transformer_engine", "xformers"):
        sys.modules[optional] = None
    warnings.filterwarnings("error", message=r".*fall back to run on the CPU.*")
    warnings.filterwarnings("error", message=r".*MLUFallback.*")

    from tianyi.models.sana_video_2b_480p.infer import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/sana_video_2b_480p/config.json",
        resident_device="mlu:0",
        generator_device="mlu:0",
    )


if __name__ == "__main__":
    main()

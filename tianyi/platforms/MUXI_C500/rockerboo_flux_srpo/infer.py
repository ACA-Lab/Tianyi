"""Generate images with rockerBOO FLUX.1-dev SRPO on MetaX C500."""

from pathlib import Path

from tianyi.models.rockerboo_flux_srpo import infer
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    return infer.load_pipeline(
        {
            **config,
            "text_encoder_device": "cuda:0",
            "text_encoder_2_device": "cuda:0",
        }
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)

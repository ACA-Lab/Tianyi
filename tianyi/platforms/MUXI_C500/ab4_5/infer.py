"""Generate images with AB4.5 on a MetaX C500."""

from pathlib import Path

from tianyi.models.ab4_5.infer import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)

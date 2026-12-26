"""Generate images with LongCat-Image-Dev on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    sys.modules["transformer_engine"] = None

    import torch_mlu  # noqa: F401

    from tianyi.models.longcat_image_pipeline import load_pipeline as load_longcat

    return load_longcat(config, offload_device="mlu")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "longcat_image_dev/config.json", __doc__)

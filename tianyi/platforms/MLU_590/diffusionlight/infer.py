"""Generate a chrome light probe with DiffusionLight on an MLU590."""

from pathlib import Path

from huggingface_hub.constants import HF_HUB_OFFLINE

from tianyi.models.diffusionlight.infer import download_checkpoints, generate
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/diffusionlight/config.json"


def load_weights(config):
    set_precision()
    return download_checkpoints(config, local_files_only=HF_HUB_OFFLINE)


if __name__ == "__main__":
    run_cli(load_weights, generate, CONFIG, __doc__)

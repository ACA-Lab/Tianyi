"""Generate an image with Kolors IP-Adapter Plus on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.kolors_ip_adapter_plus.infer import generate, load_pipeline

if __name__ == "__main__":
    load = partial(load_pipeline, device="cuda:0")
    run_cli(load, generate, Path(__file__).with_name("config.json"), __doc__)

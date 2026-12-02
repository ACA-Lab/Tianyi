"""Generate a reference-conditioned image with XLabs FLUX IP-Adapter v2."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.xlabs_ip_adapter import generate, load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)

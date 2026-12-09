"""Repair a scene perspective with Qwen Gaussian Splash on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_gaussian_splash import infer

if __name__ == "__main__":
    run_cli(
        infer.load_lightning,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )

"""Generate images with TwinFlow Z-Image-Turbo on MetaX C500."""

from pathlib import Path

from tianyi.models.twinflow import run
from tianyi.models.twinflow_z_image_turbo import infer

if __name__ == "__main__":
    run(infer.load_model, Path(infer.__file__).with_name("config.json"), __doc__)

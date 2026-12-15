"""Run the SDXL IP Composition Adapter on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.ip_composition_adapter_sdxl import infer as reference

if __name__ == "__main__":
    run_cli(
        reference.load_pipeline,
        reference.generate,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )

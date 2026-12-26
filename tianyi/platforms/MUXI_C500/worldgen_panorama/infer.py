"""Generate the WorldGen panorama on MetaX C500."""

from pathlib import Path

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.models.worldgen_panorama import infer

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=infer.generate,
    )

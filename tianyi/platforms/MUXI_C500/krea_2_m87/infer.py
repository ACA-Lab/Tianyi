"""Generate an image with the M87 style adapter on Krea 2 Turbo and MetaX C500."""

from pathlib import Path

from tianyi.models.krea_2_m87 import infer
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=infer.generate,
    )

"""Generate images with Lumina-mGPT-2.0 on two MetaX C500 cards."""

from pathlib import Path

from tianyi.models.lumina_mgpt_2 import infer as reference
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        reference.load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
        generate=reference.generate_image,
    )

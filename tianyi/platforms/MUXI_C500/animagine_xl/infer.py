"""Generate illustrations with Animagine XL on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.animagine_xl.infer import load_pipeline
from tianyi.models.text_to_image import generate_image, run_cli

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=partial(
            generate_image, original_size=(4096, 4096), target_size=(1024, 1024)
        ),
        allow_negative_prompt=True,
    )

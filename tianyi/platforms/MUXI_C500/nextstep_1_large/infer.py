"""Generate images with NextStep-1-Large on MetaX C500."""

from pathlib import Path

from tianyi.models.nextstep_1_large import infer as reference
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        reference.load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
        generate=reference.generate_image,
    )

"""Generate images with Pony Diffusion V6 XL on MetaX C500."""

from pathlib import Path

from tianyi.models.pony_diffusion_v6_xl import infer as reference
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        reference.load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )

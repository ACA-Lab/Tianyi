"""Apply the fixed Miyazaki CartoonGAN style on MetaX C500."""

from pathlib import Path

from tianyi.models.anime_background_gan_miyazaki import infer
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )

"""Generate NAI Anime v1 Full images on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.nai_anime_v1_full import infer
from tianyi.models.text_to_image import generate_image, run_cli

if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=partial(generate_image, clip_skip=2),
    )

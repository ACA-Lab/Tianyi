"""Generate NovelAI Anime V2 images on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.nai_anime_v2 import infer
from tianyi.models.text_to_image import generate_image, run_cli

if __name__ == "__main__":
    # Diffusers counts back from zero. V2 uses the penultimate CLIP layer.
    run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=partial(generate_image, clip_skip=1),
    )

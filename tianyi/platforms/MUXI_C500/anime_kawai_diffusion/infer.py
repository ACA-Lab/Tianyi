"""Generate images with Anime Kawai Diffusion on MetaX C500."""

from pathlib import Path

from tianyi.models.anime_kawai_diffusion.infer import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.anything_f222_elysium.infer import generate

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )

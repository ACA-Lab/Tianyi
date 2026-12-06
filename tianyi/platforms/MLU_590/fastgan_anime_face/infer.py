"""Generate images with FastGAN Few-Shot Anime Face on MLU590."""

from pathlib import Path

from tianyi.models.fastgan import run_cli
from tianyi.models.fastgan_anime_face import infer
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(Path(infer.__file__).with_name("config.json"), device="mlu:0")

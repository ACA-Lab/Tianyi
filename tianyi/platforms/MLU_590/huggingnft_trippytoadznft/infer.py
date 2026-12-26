"""Generate Trippy Toadz avatars on MLU590."""

from pathlib import Path

from tianyi.models.huggingnft_gan import run_cli
from tianyi.models.huggingnft_trippytoadznft import infer
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(Path(infer.__file__).with_name("config.json"), "mlu:0")

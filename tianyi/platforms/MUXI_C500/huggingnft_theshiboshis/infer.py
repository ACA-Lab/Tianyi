"""Sample the HuggingNFT The Shiboshis generator on MetaX C500."""

from pathlib import Path

from tianyi.models.huggingnft_gan import run_cli
from tianyi.models.huggingnft_theshiboshis import infer

if __name__ == "__main__":
    run_cli(Path(infer.__file__).with_name("config.json"))

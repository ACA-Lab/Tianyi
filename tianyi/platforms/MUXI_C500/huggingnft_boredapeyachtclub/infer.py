"""Sample the HuggingNFT Bored Ape Yacht Club generator on MetaX C500."""

from pathlib import Path

from tianyi.models.huggingnft_boredapeyachtclub import infer
from tianyi.models.huggingnft_gan import run_cli

if __name__ == "__main__":
    run_cli(Path(infer.__file__).with_name("config.json"))

"""Sample the HuggingNFT Mini Mutants generator on MetaX C500."""

from pathlib import Path

from tianyi.models.huggingnft_gan import run_cli
from tianyi.models.huggingnft_mini_mutants import infer

if __name__ == "__main__":
    run_cli(Path(infer.__file__).with_name("config.json"))

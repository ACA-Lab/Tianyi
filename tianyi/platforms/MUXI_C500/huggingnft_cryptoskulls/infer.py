"""Sample the HuggingNFT CryptoSkulls generator on MetaX C500."""

from pathlib import Path

from tianyi.models.huggingnft_cryptoskulls import infer
from tianyi.models.huggingnft_gan import run_cli

if __name__ == "__main__":
    run_cli(Path(infer.__file__).with_name("config.json"))

"""Sample the collection's unconditional HuggingNFT generator."""

from pathlib import Path

from tianyi.models.huggingnft_gan import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"))

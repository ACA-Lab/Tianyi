"""Sample the checkpoint published under the Pokémon DDPM 64 name."""

from pathlib import Path

from tianyi.models.unconditional_ddpm import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"))

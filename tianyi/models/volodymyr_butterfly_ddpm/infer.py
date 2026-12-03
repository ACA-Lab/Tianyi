"""Generate 64 × 64 butterfly images with Volodymyr's unconditional DDPM."""

from pathlib import Path

from tianyi.models.unconditional_ddpm import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"))

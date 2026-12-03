"""Generate 256 × 256 illustrations with the fine-tuned DDPM."""

from pathlib import Path

from tianyi.models.unconditional_ddpm import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"))

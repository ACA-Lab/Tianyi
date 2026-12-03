"""Generate images with Ideogram 4 NF4."""

from pathlib import Path

from tianyi.models.ideogram4_native import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), __doc__)

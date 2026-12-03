"""Generate with PrismML’s 2-bit Bonsai Image ternary checkpoint."""

from pathlib import Path

from tianyi.models.bonsai_gemlite import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), __doc__)

"""Generate a clip with the full-precision TurboWan 2.1 1.3B checkpoint."""

from pathlib import Path

from tianyi.models.turbowan import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), __doc__)

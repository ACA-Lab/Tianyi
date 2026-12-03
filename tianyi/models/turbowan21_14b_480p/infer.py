"""Generate a clip with TurboWan 2.1 14B 480p and the released quantized weights."""

from pathlib import Path

from tianyi.models.turbowan import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), __doc__)

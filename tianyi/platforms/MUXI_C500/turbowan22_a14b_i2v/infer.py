"""Generate a video from a reference image with quantized TurboWan 2.2 on C500."""

from pathlib import Path

from tianyi.models.turbowan import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/turbowan22_a14b_i2v/config.json"

if __name__ == "__main__":
    run_cli(CONFIG, __doc__, image_conditioned=True)

"""Generate a clip with the quantized TurboWan 2.1 14B 480P on MLU590."""

from pathlib import Path

from tianyi.models.turbowan import run_cli

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/turbowan21_14b_480p/config.json"
    )
    run_cli(config, __doc__)

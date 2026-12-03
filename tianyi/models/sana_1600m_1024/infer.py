"""Generate images with SANA-1600M 1024px."""

from pathlib import Path

from tianyi.models.sana_native import run

if __name__ == "__main__":
    run(Path(__file__).with_name("config.json"), __doc__)

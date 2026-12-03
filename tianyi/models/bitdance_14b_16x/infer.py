"""Generate images with BitDance-14B-16x."""

from pathlib import Path

from tianyi.models.bitdance import run

if __name__ == "__main__":
    run(Path(__file__).with_name("config.json"), __doc__)

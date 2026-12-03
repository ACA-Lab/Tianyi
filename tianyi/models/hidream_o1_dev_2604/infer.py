"""Generate images with HiDream O1 Image Dev 2604."""

from pathlib import Path

from tianyi.models.hidream_o1 import run

if __name__ == "__main__":
    run(Path(__file__).with_name("config.json"), __doc__)

"""Generate 256 × 256 portraits with the unconditional R3GAN checkpoint."""

from pathlib import Path

from tianyi.models.r3gan import main

if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"))

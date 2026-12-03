"""Generate video with the native SkyReels-V2-DF-1.3B-540P pipeline."""

from pathlib import Path

from tianyi.models.skyreels_native import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))

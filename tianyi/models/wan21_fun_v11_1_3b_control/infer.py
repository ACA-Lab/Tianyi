"""Generate a video from text and a pose clip with Wan2.1-Fun-V1.1-1.3B-Control."""

from pathlib import Path

from tianyi.models.wan21_fun import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))

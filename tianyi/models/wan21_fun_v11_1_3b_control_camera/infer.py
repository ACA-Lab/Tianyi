"""Generate a video from text with Wan2.1-Fun-V1.1-1.3B-Control-Camera."""

from pathlib import Path

from tianyi.models.wan21_fun import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))

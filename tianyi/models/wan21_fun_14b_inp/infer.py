"""Animate the supplied first frame with Wan2.1-Fun-14B-InP."""

from pathlib import Path

from tianyi.models.wan21_fun import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))

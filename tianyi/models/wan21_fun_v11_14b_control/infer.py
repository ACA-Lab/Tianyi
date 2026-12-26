"""Generate a video from text with Wan2.1-Fun-V1.1-14B-Control."""

from pathlib import Path

from tianyi.models.wan21_fun import generate


def main():
    generate(Path(__file__).with_name("config.json"))


if __name__ == "__main__":
    main()

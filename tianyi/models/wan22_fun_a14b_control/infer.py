"""Generate video with Wan2.2-Fun-A14B-Control."""

from pathlib import Path

from tianyi.models.wan22_fun import generate


def main():
    generate(Path(__file__).with_name("config.json"))


if __name__ == "__main__":
    main()

"""Generate a video from text with Wan2.2-VACE-Fun-A14B."""

from pathlib import Path

from tianyi.models.wan22_fun import generate


def main():
    generate(Path(__file__).with_name("config.json"), reset_teacache=True)


if __name__ == "__main__":
    main()

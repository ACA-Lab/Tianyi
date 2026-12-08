"""Generate images with HiDream O1 Image Dev 2604."""

from pathlib import Path

from tianyi.models.hidream_o1 import run


def main():
    run(Path(__file__).with_name("config.json"), __doc__, resize_output=True)


if __name__ == "__main__":
    main()

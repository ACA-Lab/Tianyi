"""Edit a reference image with the full BF16 HiDream O1 image model."""

from pathlib import Path

from tianyi.models.hidream_o1 import run


def main():
    # The sampler snaps square inputs to 2048 × 2048. ImgEdit scores at 512 × 512.
    run(
        Path(__file__).with_name("config.json"),
        __doc__,
        editing=True,
        resize_output=True,
    )


if __name__ == "__main__":
    main()

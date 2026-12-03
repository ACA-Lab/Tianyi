"""Upscale an RGB image with the AnimeSharp ESRGAN checkpoint."""

from pathlib import Path

from tianyi.models.spandrel_sr import load, main, upscale


def load_model():
    return load(Path(__file__).with_name("config.json"))


if __name__ == "__main__":
    main(load_model, upscale)

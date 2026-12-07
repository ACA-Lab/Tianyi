"""Upscale an RGB image 4× with UltraSharpV2."""

from pathlib import Path

from tianyi.models.spandrel_sr import load, main, upscale


def load_model(*, raw_network=True):
    return load(Path(__file__).with_name("config.json"), raw_network=raw_network)


if __name__ == "__main__":
    main(load_model, upscale)

"""Upscale an RGB image 4× with ClearRealityV1."""

from pathlib import Path

from tianyi.models.spandrel_sr import load, main, upscale


def load_model():
    return load(Path(__file__).with_name("config.json"), raw_network=True)


if __name__ == "__main__":
    main(load_model, upscale)

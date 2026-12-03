"""Infer scene depth and cameras using the MapAnything Apache checkpoint."""

from pathlib import Path

from tianyi.models.mapanything import load, main


def load_model():
    return load(Path(__file__).with_name("config.json"))


if __name__ == "__main__":
    main(load_model)

"""Predict metric depths in metres with the DA3NESTED-GIANT-LARGE-1.1 checkpoint."""

from pathlib import Path

from tianyi.models.depth_anything3 import depth, load, main


def load_model():
    return load(Path(__file__).with_name("config.json"))


def predict(model, image):
    return depth(model, image, 504)


if __name__ == "__main__":
    main(load_model, predict)

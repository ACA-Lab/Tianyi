"""Reconstruct a colored mesh from an RGB image with OpenLRM Objaverse Large."""

from pathlib import Path

from tianyi.models import openlrm


def load_model():
    return openlrm.load_model(Path(__file__).with_name("config.json"))


if __name__ == "__main__":
    openlrm.run(load_model)

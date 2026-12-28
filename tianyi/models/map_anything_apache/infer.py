"""Infer scene depth and cameras using the MapAnything Apache checkpoint."""

from pathlib import Path

from tianyi.models.mapanything import depth_maps as depth_maps
from tianyi.models.mapanything import infer_scene as infer_scene
from tianyi.models.mapanything import load, main


def load_model(*, device="cuda"):
    return load(Path(__file__).with_name("config.json"), device=device)


if __name__ == "__main__":
    main(load_model)

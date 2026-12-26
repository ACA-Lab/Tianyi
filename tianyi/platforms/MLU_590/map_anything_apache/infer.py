"""Estimate scene depth and cameras with MapAnything Apache on MLU590."""

from pathlib import Path

from tianyi.models.mapanything import depth_maps as depth_maps
from tianyi.models.mapanything import infer_scene as infer_scene
from tianyi.models.mapanything import main
from tianyi.platforms.MLU_590.map_anything.infer import load_model as load_mapanything

CONFIG = Path(__file__).resolve().parents[3] / "models/map_anything_apache/config.json"


def load_model():
    return load_mapanything(CONFIG)


if __name__ == "__main__":
    main(load_model)

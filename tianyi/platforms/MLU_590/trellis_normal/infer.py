"""Reconstruct a mesh from an RGBA camera-space normal map with TRELLIS Normal."""

from pathlib import Path

from tianyi.platforms.MLU_590.trellis_image_large.infer import main
from tianyi.platforms.MLU_590.trellis_image_large.infer import (
    reconstruct as reconstruct_trellis,
)

CONFIG = Path(__file__).resolve().parents[3] / "models/trellis_normal/config.json"
STEPS = 12


def reconstruct(images, output):
    reconstruct_trellis(images, output, steps=STEPS, config=CONFIG)


if __name__ == "__main__":
    main(CONFIG, __doc__, default_steps=STEPS)

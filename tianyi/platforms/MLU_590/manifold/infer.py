"""Reconstruct a mesh from a foreground RGBA image with ManiFold."""

from pathlib import Path

from tianyi.platforms.MLU_590.trellis_image_large.infer import main
from tianyi.platforms.MLU_590.trellis_image_large.infer import (
    reconstruct as reconstruct_trellis,
)

CONFIG = Path(__file__).resolve().parents[3] / "models/manifold/config.json"


def reconstruct(images, output):
    reconstruct_trellis(images, output, config=CONFIG)


if __name__ == "__main__":
    main(CONFIG, __doc__)

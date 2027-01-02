"""Reconstruct a mesh from a foreground RGBA image with ManiFold."""

from pathlib import Path

from tianyi.platforms.MLU_590.trellis_image import main, stable_pooling
from tianyi.platforms.MLU_590.trellis_image import (
    reconstruct as reconstruct_trellis,
)

CONFIG = Path(__file__).resolve().parents[3] / "models/manifold/config.json"


def reconstruct(images, output):
    reconstruct_trellis(images, output, config=CONFIG, adapt=stable_pooling)


if __name__ == "__main__":
    main(CONFIG, __doc__, adapt=stable_pooling)

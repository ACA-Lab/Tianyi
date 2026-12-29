"""Reconstruct a mesh from a foreground RGBA image with ManiFold on Ascend 910B."""

from functools import partial

from tianyi.models.manifold.infer import CONFIG
from tianyi.models.trellis_image_large.infer import main
from tianyi.platforms.Ascend_910B.trellis_image_large.infer import (
    reconstruct as reconstruct_trellis,
)

reconstruct = partial(reconstruct_trellis, config=CONFIG)

if __name__ == "__main__":
    main(CONFIG, __doc__, reconstruct_fn=reconstruct)

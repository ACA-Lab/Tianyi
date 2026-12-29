"""Reconstruct a mesh from an RGBA normal map with TRELLIS Normal on Ascend 910B."""

from tianyi.models.trellis_image_large import infer
from tianyi.models.trellis_normal.infer import CONFIG, STEPS
from tianyi.platforms.Ascend_910B import trellis_image


def reconstruct(images, output, seed=42, steps=STEPS, *, config=CONFIG):
    trellis_image.reconstruct(images, output, seed, steps, config=config)


if __name__ == "__main__":
    infer.main(CONFIG, __doc__, default_steps=STEPS, reconstruct_fn=reconstruct)

"""Reconstruct a mesh from an RGBA image with TRELLIS Image Large on Ascend 910B."""

from tianyi.models.trellis_image_large import infer
from tianyi.platforms.Ascend_910B import trellis_image
from tianyi.platforms.Ascend_910B.trellis_attention import fp32_attention


@fp32_attention()
def reconstruct(images, output, seed=42, steps=8, *, config=infer.CONFIG):
    trellis_image.reconstruct(images, output, seed, steps, config=config)


if __name__ == "__main__":
    infer.main(description=__doc__, reconstruct_fn=reconstruct)

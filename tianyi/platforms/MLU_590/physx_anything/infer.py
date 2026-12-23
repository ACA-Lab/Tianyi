"""Reconstruct a mesh with PhysX-Anything on MLU590."""

from functools import partial

from tianyi.models.physx_anything.infer import generate as reconstruct
from tianyi.models.physx_anything.infer import main
from tianyi.platforms.MLU_590.physx import load_vlm

generate = partial(reconstruct, device="mlu", loader=load_vlm)


if __name__ == "__main__":
    main(generate)

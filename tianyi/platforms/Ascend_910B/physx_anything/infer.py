"""Reconstruct an object with PhysX-Anything on Ascend 910B."""

from functools import partial

from tianyi.models.physx_anything.infer import generate as reconstruct
from tianyi.models.physx_anything.infer import main
from tianyi.platforms.Ascend_910B.physx import load_vlm

generate = partial(reconstruct, device="npu", loader=load_vlm)


if __name__ == "__main__":
    main(generate)

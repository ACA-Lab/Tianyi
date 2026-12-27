"""Refine a mesh from an RGBA view on Ascend 910B."""

from tianyi.models.ultrashape.infer import main
from tianyi.models.ultrashape.infer import refine as refine_mesh
from tianyi.platforms.Ascend_910B.device import use_fp32

COARSE_MODULE = "tianyi.platforms.Ascend_910B.ultrashape.coarse"


def refine(image, coarse, output):
    use_fp32()
    refine_mesh(image, coarse, output)


if __name__ == "__main__":
    use_fp32()
    main()

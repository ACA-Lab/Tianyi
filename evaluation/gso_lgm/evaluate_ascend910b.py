"""Score LGM on the same 30 held-out GSO views using CPU rasterization."""

import torch

from evaluation.gso_lgm.evaluate import main
from evaluation.gso_lgm.raster_ascend910b import GaussianRenderer
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(
        device=torch.device("npu:0"),
        geometry_device=torch.device("cpu"),
        renderer_cls=GaussianRenderer,
    )

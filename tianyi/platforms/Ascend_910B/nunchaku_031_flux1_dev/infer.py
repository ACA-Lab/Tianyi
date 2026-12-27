"""Generate images with Nunchaku 0.3.1 FLUX.1-dev on Ascend 910B."""

from functools import partial

from tianyi.models.nunchaku_031_flux1_dev.infer import load_pipeline
from tianyi.platforms.Ascend_910B.flux import main
from tianyi.platforms.Ascend_910B.nunchaku_031_flux1_dev.transformer import (
    load_transformer,
)

if __name__ == "__main__":
    main(
        "nunchaku_031_flux1_dev",
        partial(load_pipeline, device="npu:0", load_transformer=load_transformer),
    )

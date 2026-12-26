from functools import partial

from tianyi.models.flux_checkpoint import load_pipeline
from tianyi.platforms.Ascend_910B.flux import main

if __name__ == "__main__":
    main("flux_1_dev_abliterated", partial(load_pipeline, device="npu:0"))

from functools import partial

from tianyi.models.flux_checkpoint import load_pipeline
from tianyi.platforms.Ascend_910B.flux import main

if __name__ == "__main__":
    main("flux_dev2pro_single", partial(load_pipeline, device="npu:0"))

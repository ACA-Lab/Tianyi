from functools import partial

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.platforms.Ascend_910B.flux import main

if __name__ == "__main__":
    main(
        "flux_dev_panorama_2",
        partial(load_pipeline, device="npu:0"),
    )

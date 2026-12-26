from functools import partial

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.models.flux_srpo_rank128_rq.infer import convert_adapter
from tianyi.platforms.Ascend_910B.flux import main

if __name__ == "__main__":
    main(
        "flux_srpo_rank128_rq",
        partial(load_pipeline, convert_adapter=convert_adapter, device="npu:0"),
    )

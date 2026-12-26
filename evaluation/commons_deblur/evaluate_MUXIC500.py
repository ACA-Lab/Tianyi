"""Evaluate Genfocus K=0 on 50 Commons photographs on MetaX C500."""

import os

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    os.environ["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/genfocus:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36"
    )
    main(
        models=("genfocus_deblur",),
        benchmark="commons_deblur",
        judge_pythonpaths={
            "genfocus_deblur": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57"
        },
        judge_fast_processor=True,
    )

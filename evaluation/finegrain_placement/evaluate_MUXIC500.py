"""Evaluate Finegrain product placement on MetaX C500."""

import os

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    os.environ["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/finegrain-placement/deps"
    main(
        models=("finegrain_product_placement",),
        benchmark="finegrain_placement",
        judge_pythonpaths={
            "finegrain_product_placement": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51"
        },
    )

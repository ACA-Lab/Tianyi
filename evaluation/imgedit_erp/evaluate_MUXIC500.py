"""Evaluate 50 equirectangular panorama edits on MetaX C500."""

import os

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    model = "klein_9b_360_erp_outpaint"
    os.environ["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/erp-projection"
    main(
        models=(model,),
        benchmark="imgedit_erp",
        judge_pythonpaths={
            model: "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57"
        },
        judge_device_map="auto",
    )

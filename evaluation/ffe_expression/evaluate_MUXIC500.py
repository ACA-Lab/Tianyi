"""Evaluate PixelSmile on the 50 frozen FFE-Bench human portraits on C500."""

import os

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    os.environ["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/benchmark-data"
    main(
        models=("pixelsmile",),
        benchmark="ffe_expression",
        judge_pythonpaths={
            "pixelsmile": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51"
        },
    )

"""Restore the 50 Commons portraits and score them with ImgEdit Judge on C500."""

import os

from evaluation.imgedit.evaluate_MUXIC500 import main

if __name__ == "__main__":
    os.environ["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/pmrf"
    os.environ["TIANYI_MUXI_OMP_NUM_THREADS"] = "6"
    main(
        models=("pmrf",),
        benchmark="pmrf_faces",
        judge_device_map="auto",
        judge_pythonpaths={
            "pmrf": "/opt/tianyi/imgedit-judge:/opt/tianyi/pyramid-sd3:/opt/tianyi/transformers-4.51",
        },
    )

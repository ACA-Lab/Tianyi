"""Evaluate AnyLight on 50 HY3D-Bench relighting pairs with ImgEdit Judge."""

import os

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    os.environ["TIANYI_ASCEND_PYTHONPATH"] = "/opt/klein"
    main(
        ascend=True,
        prepare_module="evaluation.anylight._prepare_ascend910b",
        judge_451=("anylight",),
        benchmark="anylight",
    )

"""Run the official VBench T2V judges in the MLU590 image."""

import os
import sys

if __name__ == "__main__":
    sys.modules["transformer_engine"] = None

    from evaluation.vbench_t2v._score import main

    if os.environ.get("TIANYI_VBENCH_CPU") == "1":
        main("cpu", incomplete_metric="vbench_macro_mean_15")
    else:
        from tianyi.platforms.MLU_590.precision import set_precision

        set_precision()
        main("mlu:0", incomplete_metric="vbench_macro_mean_15")

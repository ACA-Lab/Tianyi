"""Run the official VBench T2V judges on MLU590."""

import sys

if __name__ == "__main__":
    sys.modules["transformer_engine"] = None

    from evaluation.vbench_t2v._score import main
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    main("mlu:0")

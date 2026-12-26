"""Run the VBench judges on CPU in the Ascend image."""

import os
import sys
from collections import OrderedDict


def main():
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    sys.modules["torch_npu"] = None
    import torch

    from evaluation.vbench_t2v._score import main as score

    torch.set_num_threads(8)
    with torch.serialization.safe_globals([(OrderedDict, "typing.OrderedDict")]):
        score()


if __name__ == "__main__":
    main()

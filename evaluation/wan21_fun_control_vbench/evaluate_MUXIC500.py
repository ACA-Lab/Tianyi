"""Score a Wan2.1 Fun Control clip on the shared C500 CPU runtime."""

from collections import OrderedDict

import torch

from evaluation.wan21_fun_control_vbench.evaluate import main

if __name__ == "__main__":
    with torch.serialization.safe_globals([(OrderedDict, "typing.OrderedDict")]):
        main(device="cpu")

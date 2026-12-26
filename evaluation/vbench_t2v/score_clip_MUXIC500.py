"""Score a single VBench clip with the MetaX PyTorch runtime."""

from collections import OrderedDict

import torch

from evaluation.vbench_t2v.score_clip import main

if __name__ == "__main__":
    with torch.serialization.safe_globals([(OrderedDict, "typing.OrderedDict")]):
        main()

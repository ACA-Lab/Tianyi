"""Score frozen VBench I2V clips in the MetaX PyTorch environment."""

from collections import OrderedDict

import torch

from evaluation.vbench_i2v._score import main

if __name__ == "__main__":
    with torch.serialization.safe_globals([(OrderedDict, "typing.OrderedDict")]):
        main()

"""Run the assigned VBench T2V protocol with the MetaX runtime."""

from collections import OrderedDict

import torch

from evaluation.vbench_t2v._assigned_score import main
from evaluation.vbench_t2v._score_MUXIC500 import configure

if __name__ == "__main__":
    with torch.serialization.safe_globals([(OrderedDict, "typing.OrderedDict")]):
        main(configure=configure)

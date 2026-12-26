"""Run the X-Dance scorer with the AMT checkpoint's OrderedDict alias."""

from collections import OrderedDict

import torch

from evaluation.steadydancer_xdance.protocol import score

if __name__ == "__main__":
    with torch.serialization.safe_globals([(OrderedDict, "typing.OrderedDict")]):
        score()

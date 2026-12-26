"""Generate AnimateLCM clips on MetaX C500."""

from runpy import run_module

import torch

if __name__ == "__main__":
    torch.set_num_threads(4)
    run_module("tianyi.models.animate_lcm.infer", run_name="__main__")

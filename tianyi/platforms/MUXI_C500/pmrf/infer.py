"""Run PMRF with PyTorch neighborhood attention on MetaX C500."""

import os
import runpy

import torch

if __name__ == "__main__":
    os.environ["K_DIFFUSION_USE_COMPILE"] = "0"
    os.environ["K_DIFFUSION_USE_FLASH_2"] = "0"
    torch.set_num_threads(6)
    runpy.run_module("tianyi.models.pmrf.infer", run_name="__main__")

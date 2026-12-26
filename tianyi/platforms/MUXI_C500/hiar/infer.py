"""Run HiAR's timestep-first sampler on MetaX C500."""

import os
from runpy import run_module

if __name__ == "__main__":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    run_module("tianyi.models.hiar.infer", run_name="__main__", alter_sys=True)

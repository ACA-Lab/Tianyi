"""Reduce reconstruction artifacts in rendered images on MetaX C500."""

import os
from runpy import run_module

if __name__ == "__main__":
    os.environ["MUXI_DISABLE_TEXT_ENCODER"] = "1"
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    run_module("tianyi.models.fixer.infer", run_name="__main__")

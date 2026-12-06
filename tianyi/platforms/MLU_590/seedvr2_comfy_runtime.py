"""Run the standalone SeedVR2 CLI with its MLU device hooks."""

import runpy
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

import torch_mlu  # noqa: F401
from src.optimization.mlu_device import install_memory_backend

from tianyi.models.seedvr2_comfy.infer import ENTRY


def run_cli(args):
    # SDPA needs no NVIDIA Transformer Engine bindings.
    transformer_engine = ModuleType("transformer_engine")
    transformer_engine.__spec__ = ModuleSpec("transformer_engine", loader=None)
    sys.modules["transformer_engine"] = transformer_engine
    install_memory_backend()
    original_argv = sys.argv
    try:
        sys.argv = [ENTRY, *map(str, args)]
        runpy.run_path(ENTRY, run_name="__main__")
    finally:
        sys.argv = original_argv

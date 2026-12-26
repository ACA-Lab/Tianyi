"""Allow MMCV to import its CPU PyTorch implementations without CUDA extensions."""

import sys
from types import ModuleType


class MissingCompiledOps(ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def unavailable(*args, **kwargs):
            raise RuntimeError(f"GenEval CPU scoring does not provide mmcv._ext.{name}")

        return unavailable


sys.modules["mmcv._ext"] = MissingCompiledOps("mmcv._ext")

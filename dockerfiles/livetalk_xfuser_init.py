"""Load xFuser pipeline exports when requested by the caller."""

from importlib import import_module

_EXPORTS = [
    "xFuserPixArtAlphaPipeline",
    "xFuserPixArtSigmaPipeline",
    "xFuserStableDiffusion3Pipeline",
    "xFuserFluxPipeline",
    "xFuserLattePipeline",
    "xFuserHunyuanDiTPipeline",
    "xFuserCogVideoXPipeline",
    "xFuserConsisIDPipeline",
    "xFuserArgs",
    "EngineConfig",
    "xDiTParallel",
]
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = "xfuser.model_executor.pipelines"
    if name in ("xFuserArgs", "EngineConfig"):
        module = "xfuser.config"
    elif name == "xDiTParallel":
        module = "xfuser.parallel"
    return getattr(import_module(module), name)

"""Load the recorded TwinFlow transformer and keep sampler integration in FP64."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path("/opt/tianyi/twinflow")


def load_transformer(filename):
    name = f"diffusers.models.transformers.tianyi_{Path(filename).stem}"
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sampling_loop(noise, model, **kwargs):
    from unified_sampler import UnifiedSampler

    device = noise.device

    def predict(latents, t, tt, **conditions):
        return model(
            latents.to(device), t=t.to(device), tt=tt.to(device), **conditions
        ).cpu()

    return UnifiedSampler().sampling_loop(noise.cpu(), predict, **kwargs)

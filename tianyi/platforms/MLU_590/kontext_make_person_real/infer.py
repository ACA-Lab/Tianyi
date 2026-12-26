"""Edit a portrait with Kontext Make Person Real on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.kontext_dev import load_pipeline

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/kontext_make_person_real/config.json"
)


@torch.no_grad()
def materialize_cpu_weights(pipe):
    seen = set()
    for component in pipe.components.values():
        if not isinstance(component, torch.nn.Module):
            continue
        for tensor in (*component.parameters(), *component.buffers()):
            if id(tensor) not in seen:
                seen.add(id(tensor))
                tensor.data = tensor.detach().clone(memory_format=torch.preserve_format)


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.kontext_dev.model import edit

    run_cli(
        partial(load_pipeline, prepare=materialize_cpu_weights),
        partial(edit, generator_device="mlu:0"),
        CONFIG,
        __doc__,
    )

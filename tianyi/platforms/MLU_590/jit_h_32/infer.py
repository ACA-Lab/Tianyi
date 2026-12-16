"""Run JiT-H/32 with the A100 class labels and initial noise on MLU590."""

import sys
from contextlib import ExitStack
from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def main():
    prepare_runtime()
    from diffusers import DiffusionPipeline

    from tianyi.models.jit_h_32.infer import main as generate

    signature_types = DiffusionPipeline._get_signature_types.__func__

    def jit_types(cls):
        # Diffusers 0.36 skips the postponed Optional[Dict] annotation.
        types = signature_types(cls)
        if cls.__name__ == "JiTPipeline":
            types.setdefault("id2label", (dict, type(None)))
        return types

    def prepare_pipeline(pipe):
        module = sys.modules[type(pipe).__module__]
        randn = module.randn_tensor

        def initial_noise(shape, *, generator, **kwargs):
            native = randn(shape, generator=generator, **kwargs)
            samples, _ = normal_noise(generator.initial_seed(), native.numel())
            return torch.from_numpy(samples).reshape_as(native).to(native.device)

        stack.enter_context(patch.object(module, "randn_tensor", initial_noise))

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                DiffusionPipeline, "_get_signature_types", classmethod(jit_types)
            )
        )
        generate(device="mlu:0", prepare_pipeline=prepare_pipeline)


if __name__ == "__main__":
    main()

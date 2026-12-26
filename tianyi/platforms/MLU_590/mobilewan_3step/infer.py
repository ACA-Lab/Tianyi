"""Run MobileWan on MLU590 with the author's three-step sampler."""

import sys
from functools import partial

import torch

from tianyi.platforms.MLU_590.modelscope_text_to_video.initial_noise import (
    initial_noise,
)
from tianyi.platforms.MLU_590.precision import set_precision


def restore_version_counters(transformer):
    # Pruning creates inference tensors. Loading the checkpoint updates them in place.
    for module in transformer.modules():
        for name, param in module.named_parameters(recurse=False):
            if param.is_inference():
                weight = torch.nn.Parameter(param.detach().clone(), param.requires_grad)
                setattr(module, name, weight)
        for name, buffer in module.named_buffers(recurse=False):
            if buffer.is_inference():
                setattr(module, name, buffer.detach().clone())


def load_pipeline(device):
    import sample

    from tianyi.models.mobilewan_3step.infer import load_pipeline as load

    class Scheduler(sample.FlowMatchEulerDiscreteLowStepScheduler):
        def set_timesteps(self, num_inference_steps=None, device=None):
            # Build the FP32 schedule on the CPU before copying it to the card.
            super().set_timesteps(num_inference_steps, device="cpu")
            self.timesteps = self.timesteps.to(device)
            self.sigmas = self.sigmas.to(device)

    pipe = load(device, restore_version_counters)
    pipe.scheduler = Scheduler(shift=5)
    return pipe


if __name__ == "__main__":
    for package in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[package] = None
    set_precision()
    from tianyi.models.mobilewan_3step.infer import main

    # 81 frames at 832 × 480 map to 21 latent frames at 52 × 30.
    noise = partial(initial_noise, shape=(1, 48, 21, 30, 52), dtype=torch.float32)
    main("mlu:0", load_pipeline, noise)

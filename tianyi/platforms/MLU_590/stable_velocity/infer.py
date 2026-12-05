"""Run Stable Velocity with MLU model forwards and CPU FP64 SDE steps."""

from functools import partial

import torch
import torch_mlu  # noqa: F401
from samplers import euler_maruyama_sampler

from tianyi.models.stable_velocity.infer import generate, load_model, main


class MLUForward:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.use_projector = model.use_projector

    def __call__(self, state, time, **kwargs):
        velocity, projections = self.model(
            state.to(self.device), time.to(self.device), **kwargs
        )
        return velocity.cpu(), projections


def sample(model, latents, y, **options):
    return euler_maruyama_sampler(
        MLUForward(model, latents.device), latents, y, **options
    )


if __name__ == "__main__":
    torch.mlu.set_device(0)
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    main(
        load=partial(load_model, device="mlu:0", checkpoint_device="cpu"),
        render=partial(generate, device="mlu:0", sampler=sample),
    )

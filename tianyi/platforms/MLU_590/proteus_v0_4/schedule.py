"""Cache the 20-step KDPM2 schedule shared by scaled-linear SDXL pipelines."""

import hashlib

import numpy as np
import torch
from diffusers import KDPM2AncestralDiscreteScheduler

from tianyi.platforms.MLU_590.a100_noise import cache_directory

NAMES = (
    "timesteps",
    "sigmas",
    "sigmas_interpol",
    "sigmas_up",
    "sigmas_down",
    "log_sigmas",
)
DIGEST = "a94d777480e5d807f805ecdad8c5715728f6c53ddac6d36ee6144bf35ebbae64"


def check_schedule(arrays):
    digest = hashlib.sha256()
    for name in NAMES:
        digest.update(arrays[name].tobytes())
    if digest.hexdigest() != DIGEST:
        raise ValueError("Expected the A100 KDPM2 schedule from Diffusers 0.36.0")


def build():
    scheduler = KDPM2AncestralDiscreteScheduler(
        beta_schedule="scaled_linear", timestep_spacing="leading", steps_offset=1
    )
    scheduler.set_timesteps(20, device="cuda:0")
    arrays = {name: getattr(scheduler, name).cpu().numpy() for name in NAMES}
    check_schedule(arrays)
    path = cache_directory() / "kdpm2-scaled-linear-20.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    print(path)


class Scheduler(KDPM2AncestralDiscreteScheduler):
    def set_timesteps(self, num_inference_steps, device=None, num_train_timesteps=None):
        super().set_timesteps(num_inference_steps, device, num_train_timesteps)
        if device is None or torch.device(device).type != "mlu":
            return
        # CUDA and CPU interpolation differ at two steps of the 20-step schedule.
        if num_inference_steps != 20:
            raise ValueError("Proteus v0.4 uses 20 KDPM2 steps")
        with np.load(cache_directory() / "kdpm2-scaled-linear-20.npz") as arrays:
            check_schedule(arrays)
            for name in NAMES:
                target = getattr(self, name)
                setattr(self, name, torch.from_numpy(arrays[name]).to(target))


if __name__ == "__main__":
    build()

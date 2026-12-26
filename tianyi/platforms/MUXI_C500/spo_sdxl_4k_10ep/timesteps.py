"""Reproduce the FP16 time projection used with SPO's 50-step Euler schedule."""

import json
from pathlib import Path

import numpy as np
import torch


def project_tile(inputs, weights):
    # Each group of eight FP16 products shares an exponent with the accumulator.
    acc = np.zeros((len(inputs), len(weights)), dtype=np.float32)
    for start in range(0, inputs.shape[1], 8):
        x = inputs[:, None, start : start + 8]
        w = weights[None, :, start : start + 8]
        exponents = np.where(x * w == 0, -80, np.frexp(x)[1] + np.frexp(w)[1] - 2)
        exponent = np.maximum(
            exponents.max(axis=-1), np.where(acc == 0, -80, np.frexp(acc)[1] - 1)
        )
        step = np.ldexp(np.float32(1), exponent - 24)
        units = np.trunc(acc / step) + np.trunc(x * w / step[..., None]).sum(
            axis=-1, dtype=np.float64
        )
        # The MMA accumulator truncates toward zero on conversion back to FP32.
        exact = units * step
        acc = exact.astype(np.float32)
        np.nextafter(acc, np.float32(0), out=acc, where=np.abs(acc) > np.abs(exact))
    return torch.from_numpy(acc).half()


def install_schedule(pipe):
    schedule = json.loads(Path(__file__).with_name("schedule.json").read_text())
    frequencies = torch.tensor(schedule["frequencies"], dtype=torch.float32)
    scheduler = pipe.scheduler
    set_timesteps = scheduler.set_timesteps

    def euler_steps(*args, **kwargs):
        set_timesteps(*args, **kwargs)
        scheduler.sigmas.copy_(torch.tensor(schedule["sigmas"], dtype=torch.float32))

    def time_features(timesteps):
        angles = timesteps.float().cpu()[:, None] * frequencies
        return torch.cat((angles.cos(), angles.sin()), dim=-1).to(timesteps.device)

    layer = pipe.unet.time_embedding.linear_1
    weights = layer.weight.detach().float().cpu().numpy()
    bias = layer.bias.detach().cpu()

    def project(features):
        inputs = features.float().cpu().numpy()
        # Store the 128, 128 and 64 channel partial sums in FP16 before reduction.
        parts = [
            project_tile(inputs[:, i : i + 128], weights[:, i : i + 128])
            for i in range(0, inputs.shape[-1], 128)
        ]
        return (torch.stack(parts).float().sum(0).half() + bias).to(features.device)

    scheduler.set_timesteps = euler_steps
    pipe.unet.time_proj.forward = time_features
    layer.forward = project

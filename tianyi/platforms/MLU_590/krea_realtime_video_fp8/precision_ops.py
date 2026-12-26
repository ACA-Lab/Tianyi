"""Keep the Krea sampler's FP64 and complex128 arithmetic on the host."""

from contextvars import ContextVar

import torch

_host_timestep = ContextVar("host_timestep")


def call_transformer(session, index, transformer, **kwargs):
    from v2v import get_denoising_schedule

    live = kwargs["timestep"]
    if index is None:
        host = torch.zeros(live.shape, dtype=live.dtype)
    else:
        if not hasattr(session, "_host_denoising_steps"):
            timesteps = transformer.scheduler.timesteps.cpu()
            timesteps = torch.cat((timesteps, torch.zeros(1, dtype=timesteps.dtype)))
            session._host_denoising_steps = get_denoising_schedule(
                timesteps,
                session.params.strength,
                steps=session.params.num_denoising_steps,
            )
        host = (
            torch.ones(live.shape, dtype=live.dtype)
            * session._host_denoising_steps[index]
        )
    token = _host_timestep.set(host.flatten())
    try:
        return transformer(**kwargs)
    finally:
        _host_timestep.reset(token)


def flow_to_x0(scheduler, prediction, noisy):
    dtype, device = prediction.dtype, prediction.device
    positions = _host_timestep.get()
    timesteps = scheduler.timesteps.cpu().double()
    sigmas = scheduler.sigmas.cpu().double()
    indices = (timesteps.unsqueeze(0) - positions.unsqueeze(1)).abs().argmin(dim=1)
    sigma = sigmas[indices].reshape(-1, 1, 1, 1)
    value = noisy.cpu().double() - sigma * prediction.cpu().double()
    return value.to(dtype).to(device)


def time_embedding_input(dimension, hidden):
    from wan.modules.model import sinusoidal_embedding_1d

    embedding = sinusoidal_embedding_1d(dimension, _host_timestep.get())
    return embedding.to(hidden.dtype).to(hidden.device)

"""Keep Helios pyramid sampling and FP64 scheduler state on their supported devices."""

from contextlib import contextmanager

import torch

from tianyi.models.diffusers_video_checkpoint import load_pipeline as load_checkpoint
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config, *, pipeline_class=None):
    if pipeline_class is None:
        from diffusers import HeliosPyramidPipeline

        pipeline_class = HeliosPyramidPipeline
    set_precision()
    torch.set_num_threads(4)
    pipe = load_checkpoint(config, pipeline_class=pipeline_class)
    scheduler = pipe.scheduler
    set_timesteps = scheduler.set_timesteps
    step = scheduler.step

    def set_cpu_timesteps(*args, **kwargs):
        kwargs["device"] = "cpu"
        return set_timesteps(*args, **kwargs)

    def step_on_cpu(
        model_output, timestep, sample, generator=None, return_dict=True, **kwargs
    ):
        device = sample.device
        step_kwargs = {
            key: value.cpu() if torch.is_tensor(value) else value
            for key, value in kwargs.items()
        }
        result = step(
            model_output.cpu(),
            timestep.cpu() if torch.is_tensor(timestep) else timestep,
            sample.cpu(),
            generator=generator,
            return_dict=return_dict,
            **step_kwargs,
        )
        if return_dict:
            result.prev_sample = result.prev_sample.to(device)
            return result
        return tuple(
            value.to(device) if torch.is_tensor(value) else value for value in result
        )

    def move_timestep(module, args, kwargs):
        # The original learned timestep embedding starts with an FP32 cast.
        kwargs["timestep"] = kwargs["timestep"].float().to("mlu:0")
        return args, kwargs

    scheduler.set_timesteps = set_cpu_timesteps
    scheduler.step = step_on_cpu
    pipe.transformer.register_forward_pre_hook(move_timestep, with_kwargs=True)
    return pipe


@contextmanager
def inference(*, patch_covariance=True):
    solve, cholesky, cholesky_ex = (
        torch.linalg.solve,
        torch.linalg.cholesky,
        torch.linalg.cholesky_ex,
    )

    def solve_coefficients(matrix, rhs, *args, **kwargs):
        if matrix.device.type != "mlu":
            return solve(matrix, rhs, *args, **kwargs)
        return solve(matrix.cpu(), rhs.cpu(), *args, **kwargs).to(matrix.device)

    def covariance_factor(matrix, *args, **kwargs):
        if matrix.device.type != "mlu":
            return cholesky(matrix, *args, **kwargs)
        return cholesky(matrix.cpu(), *args, **kwargs).to(matrix.device)

    def covariance_factor_ex(matrix, *args, **kwargs):
        if matrix.device.type != "mlu":
            return cholesky_ex(matrix, *args, **kwargs)
        result = cholesky_ex(matrix.cpu(), *args, **kwargs)
        return type(result)(tuple(value.to(matrix.device) for value in result))

    # The original multivariate normal still draws on the accelerator.
    try:
        torch.linalg.solve = solve_coefficients
        if patch_covariance:
            torch.linalg.cholesky = covariance_factor
            torch.linalg.cholesky_ex = covariance_factor_ex
        with torch.inference_mode():
            yield
    finally:
        torch.linalg.solve = solve
        torch.linalg.cholesky = cholesky
        torch.linalg.cholesky_ex = cholesky_ex

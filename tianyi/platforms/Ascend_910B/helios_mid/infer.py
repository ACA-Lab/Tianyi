"""Generate short videos with Helios-Mid on one Ascend 910B."""

from math import prod
from pathlib import Path

import torch
from diffusers import HeliosPyramidPipeline, HeliosScheduler

from tianyi.models.diffusers_video_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli, write_truncated_video
from tianyi.platforms.Ascend_910B.device import use_fp32


class HostScheduler(HeliosScheduler):
    # UniPC builds a float64 schedule and keeps a history of prior predictions.
    def set_timesteps(self, num_inference_steps, stage_index, **kwargs):
        kwargs["device"] = "cpu"
        super().set_timesteps(num_inference_steps, stage_index, **kwargs)

    def step(self, model_output, timestep, sample, **kwargs):
        result = super().step(
            model_output.cpu(), timestep.cpu(), sample.cpu(), **kwargs
        )
        return (result[0].to(sample.device),)


class HeliosPipeline(HeliosPyramidPipeline):
    def sample_block_noise(
        self,
        batch_size,
        channel,
        num_frames,
        height,
        width,
        patch_size=(1, 2, 2),
        device=None,
    ):
        _, ph, pw = patch_size
        size = ph * pw
        gamma = self.scheduler.config.gamma
        covariance = torch.eye(size) * (1 + gamma) - gamma
        covariance.diagonal().add_(1e-6)
        # Factor the covariance on CPU, then draw from the NPU's global RNG.
        scale = torch.linalg.cholesky(covariance)
        distribution = torch.distributions.MultivariateNormal(
            torch.zeros(size, device=device),
            scale_tril=scale.to(device),
            validate_args=False,
        )
        grid = (batch_size, channel, num_frames, height // ph, width // pw)
        blocks = distribution.sample((prod(grid),)).view(*grid, ph, pw)
        return blocks.permute(0, 1, 2, 3, 5, 4, 6).reshape(
            batch_size, channel, num_frames, height, width
        )


def move_timestep(module, args, kwargs):
    kwargs["timestep"] = kwargs["timestep"].to(kwargs["hidden_states"].device)


def load(config):
    pipe = load_pipeline(config, pipeline_class=HeliosPipeline)
    pipe.scheduler = HostScheduler.from_config(pipe.scheduler.config)
    pipe.transformer.register_forward_pre_hook(move_timestep, with_kwargs=True)
    return pipe


if __name__ == "__main__":
    use_fp32()
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    config = Path(__file__).resolve().parents[3] / "models/helios_mid/config.json"
    run_cli(
        load,
        config,
        write_truncated_video,
        device="npu:0",
        placement_override="resident",
    )

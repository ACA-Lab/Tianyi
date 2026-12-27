"""Generate HumanML3D motion sequences on Ascend 910B."""

from functools import partial

import torch

from tianyi.models.motionstreamer.infer import generate, main
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_noise, start_generator
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32


def generate_motion(worker, models, prompt, seed, device, end_latent, sampling):
    sampler, _, _ = models
    diffusion = sampler.diff_loss.gen_diffusion
    # One 16D token covers four frames. Sampling stops at the end token or 312 frames.
    tokens = 312 // 4
    initial = cpu_noise(worker, seed, (tokens, 1, 16), torch.float32)
    diffusion.initial_noise = iter(initial.to(device))
    diffusion.step_noise = Philox(seed, tokens * diffusion.num_timesteps)
    return generate(models, prompt, seed, device, end_latent, sampling)


if __name__ == "__main__":
    use_fp32()
    with start_generator() as worker:
        main("npu:0", partial(generate_motion, worker))

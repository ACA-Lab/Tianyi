"""Guide FLUX.1-dev with a rendered OpenPose skeleton on MLU590."""

import torch

from tianyi.models.raulc_flux_openpose.infer import pose_map
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.xlabs_controlnet import run


def pose_noise(num_samples, height, width, device, dtype, seed):
    from src.flux.sampling import get_noise

    native = get_noise(num_samples, height, width, device, dtype, seed)
    noise, _ = normal_noise(seed, native.numel())
    return torch.from_numpy(noise).view(native.shape).to(dtype).to(device)


if __name__ == "__main__":
    run("raulc_flux_openpose", __doc__, annotator=pose_map, noise=pose_noise)

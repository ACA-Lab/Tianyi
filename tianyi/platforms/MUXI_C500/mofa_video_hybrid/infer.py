"""Animate a source image with MOFA Hybrid on MetaX C500."""

from unittest.mock import patch

import torch
from diffusers.utils import import_utils
from diffusers.utils.torch_utils import randn_tensor

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def sample_noise(*args, **kwargs):
    noise = randn_tensor(*args, **kwargs)
    if not noise.is_cuda:
        return noise
    # MOFA seeds each clip before its first device draw. Augmentation runs on CPU.
    values = normal(torch.cuda.initial_seed(), noise.numel())
    return torch.from_numpy(values).reshape_as(noise).to(noise)


def main():
    import_utils._peft_available = False
    from pipeline import pipeline

    from tianyi.models.mofa_video_hybrid import infer

    with patch.object(pipeline, "randn_tensor", sample_noise):
        infer.main()


if __name__ == "__main__":
    main()

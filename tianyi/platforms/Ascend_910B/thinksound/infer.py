"""Generate stereo sound for a video on Ascend 910B."""

import soundfile
import torch

from tianyi.models.thinksound.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


def latent_noise(shape, *, device):
    generator = torch.Generator().manual_seed(torch.initial_seed())
    return draw_noise(shape, generator=generator, device=device, dtype=torch.float32)


def save_audio(path, audio, sample_rate):
    soundfile.write(path, audio.T.contiguous().numpy(), sample_rate, subtype="PCM_16")


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", randn=latent_noise, save=save_audio)

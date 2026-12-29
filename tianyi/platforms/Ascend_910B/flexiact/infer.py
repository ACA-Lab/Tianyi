"""Transfer the FlexiAct rotate action to a still image on Ascend 910B."""

import json
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.autoencoders import vae
from diffusers.schedulers import scheduling_dpm_cogvideox
from diffusers.utils import export_to_video

from tianyi.models.flexiact import infer
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.cogvideox import use_cpu_rotary
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise, sfu_pair


def generate(pipe, request, sampling, device):
    # The video and VAE posterior share a stream. DPM starts at the same seed again.
    seed = request["seed"]
    video = PhiloxNoise(seed, pair=sfu_pair)
    dpm = PhiloxNoise(seed, pair=sfu_pair)

    def randn(shape, *, device, dtype=torch.float32, generator=None):
        stream = video if generator is None else dpm
        return stream(shape, device=device, dtype=dtype)

    with (
        patch.object(vae, "randn_tensor", randn),
        patch.object(scheduling_dpm_cogvideox, "randn_tensor", randn),
    ):
        return infer.generate(
            pipe, request, sampling, device=device, randn=randn, generator=dpm.generator
        )


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    use_fp32()
    torch.set_num_threads(4)
    device = torch.device("npu:0")
    pipe = infer.load_pipeline(config, device=device)
    use_cpu_rotary(pipe)
    for request in requests:
        frames, output = generate(pipe, request, config["sampling"], device)
        export_to_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()

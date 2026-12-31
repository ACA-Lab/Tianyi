"""Generate a two-stage LTX-Video 0.9.8 clip with the original ComfyUI executor."""

import asyncio
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401

from tianyi.models.comfy_video import image_requests, prepare_workspace
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.ltxv import sampler_noise
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise, sfu_pair


@contextmanager
def stage_noise():
    import comfy.k_diffusion.sampling as sampling
    import comfy.sample

    prepare = comfy.sample.prepare_noise
    randn, randn_like = torch.randn, torch.randn_like
    stream = None

    def start(latent_image, seed, noise_inds=None):
        nonlocal stream
        # Each pass restarts the stream shared by VAE decoding and film grain.
        stream = PhiloxNoise(seed, pair=sfu_pair)
        return prepare(latent_image, seed, noise_inds)

    def decode(x, *args, **kwargs):
        if stream is not None and x.device.type == "npu" and not args and not kwargs:
            return stream.like(x)
        return randn_like(x, *args, **kwargs)

    def grain(*shape, **kwargs):
        out = kwargs.get("out")
        if stream is not None and out is not None and out.device.type == "npu":
            return out.copy_(stream.like(out))
        return randn(*shape, **kwargs)

    with (
        patch.object(comfy.sample, "prepare_noise", start),
        patch.object(sampling, "default_noise_sampler", sampler_noise),
        patch.object(torch, "randn_like", decode),
        patch.object(torch, "randn", grain),
    ):
        yield


def main():
    requests = image_requests(__doc__)
    source = (
        Path(__file__).resolve().parents[3] / "models" / "ltx_video_098_13b_distilled"
    )
    config = json.loads((source / "config.json").read_text())
    graph = json.loads((source / "workflow.json").read_text())
    torch.npu.set_device(0)
    sys.argv[1:] = [
        "--use-pytorch-cross-attention",
        "--front-end-root",
        "/opt/tianyi/comfy-ltx098",
    ]
    import comfy.options

    comfy.options.enable_args_parsing()
    from tianyi.models.ltx_video_098 import generate

    with TemporaryDirectory() as directory, cpu_generator(), stage_noise():
        work = Path(directory)
        prepare_workspace(work, config["models"])
        asyncio.run(generate(work, graph, requests))


if __name__ == "__main__":
    main()

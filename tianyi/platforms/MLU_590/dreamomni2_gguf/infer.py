"""Run DreamOmni2 GGUF and the Kontext editor on one MLU590."""

import os
from math import prod
from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def server_environment():
    root = "/opt/tianyi/llama-vision"
    site = "/torch/venv3/pytorch/lib/python3.12/site-packages"
    libraries = [
        root,
        "/usr/local/neuware/lib64",
        f"{site}/torch/lib",
        f"{site}/torch_mlu/csrc/lib",
    ]
    if current := os.getenv("LD_LIBRARY_PATH"):
        libraries.append(current)
    return {
        **os.environ,
        "LD_PRELOAD": "/usr/lib/x86_64-linux-gnu/libpython3.12.so.1.0",
        "GGML_BACKEND_PATH": f"{root}/libggml-mlu.so",
        "LD_LIBRARY_PATH": ":".join(libraries),
    }


def main():
    prepare_runtime()
    from dreamomni2 import pipeline_dreamomni2

    from tianyi.models.dreamomni2_gguf.infer import main as edit

    randn = pipeline_dreamomni2.randn_tensor

    def draw(shape, generator, device, dtype):
        native = randn(shape, generator=generator, device=device, dtype=dtype)
        noise, _ = normal_noise(generator.initial_seed(), prod(shape))
        noise += 0.0  # Match CUDA's addition of the zero mean.
        return torch.from_numpy(noise).reshape(shape).to(native.dtype).to(native.device)

    with patch.object(pipeline_dreamomni2, "randn_tensor", draw):
        edit(
            device="mlu:0",
            server_devices=("--device", "MLU0", "--mmproj-device", "MLU0"),
            server_env=server_environment(),
        )


if __name__ == "__main__":
    main()

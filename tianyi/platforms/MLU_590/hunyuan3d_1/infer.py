"""Reconstruct a vertex-colored Hunyuan3D-1 mesh on MLU590."""

import argparse
import json
import math
import random
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from huggingface_hub import snapshot_download
from infer import Image2Views, Removebg, Views2Mesh

from tianyi.models.hunyuan3d_1 import infer as standard
from tianyi.platforms.MLU_590.a100_noise import normal_noise


def sample_views(pipeline, image, *, seed, **kwargs):
    offset = 0
    randn = torch.randn
    randn_like = torch.randn_like

    def draw(shape, dtype, device):
        nonlocal offset
        values, offset = normal_noise(seed, math.prod(shape), offset)
        # The CUDA normal kernel adds the zero mean before casting to FP16.
        values += 0.0
        return torch.from_numpy(values).reshape(shape).to(dtype).to(device)

    def noise(*shape, **options):
        device = options.get("device")
        if device is None or torch.device(device).type != "mlu":
            return randn(*shape, **options)
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        return draw(shape, options.get("dtype") or torch.get_default_dtype(), device)

    def noise_like(x, **options):
        if x.device.type != "mlu":
            return randn_like(x, **options)
        # Assign in NCHW order even if the last convolution returned channels-last.
        return torch.empty_like(x).copy_(draw(x.shape, x.dtype, x.device))

    with (
        patch.object(torch, "randn", noise),
        patch.object(torch, "randn_like", noise_like),
    ):
        return pipeline(image, seed=seed, **kwargs)


def load_model():
    torch.mlu.set_device(0)
    torch.set_num_threads(4)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    config = Path(standard.__file__).with_name("config.json")
    checkpoint = Path(snapshot_download(**json.loads(config.read_text())))
    remove_background = Removebg()
    views = Image2Views(
        device="mlu:0",
        use_lite=False,
        save_memory=False,
        std_pretrain=str(checkpoint / "mvd_std"),
    )
    mesh = Views2Mesh(
        str(standard.UPSTREAM / "svrm/configs/svrm.yaml"),
        str(checkpoint / "svrm/svrm.safetensors"),
        device="mlu:0",
        use_lite=False,
        save_memory=False,
    )
    return remove_background, views, mesh


def reconstruct(model, image, output, seed, steps=50):
    remove_background, views, mesh = model

    generate_views = partial(sample_views, views)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)
    return standard.reconstruct(
        (remove_background, generate_views, mesh), image, output, seed, steps
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    reconstruct(load_model(), args.image, args.output_dir, args.seed, args.steps)


if __name__ == "__main__":
    main()

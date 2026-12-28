"""Edit a single image with NextStep-1-Large-Edit on Ascend 910B."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from _imm_normal import normal
from transformers.modeling_attn_mask_utils import AttentionMaskConverter

from tianyi.models.image_to_image import run_cli
from tianyi.models.nextstep_1_large_edit import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import philox_words


def load_vae(path):
    from vae.nextstep_ae import AutoencoderKL, AutoEncoderParams

    # Upstream falls back to random weights if loading fails.
    params = AutoEncoderParams(**json.loads((path / "config.json").read_text()))
    vae = AutoencoderKL(params)
    vae.load_state_dict(
        torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=True)
    )
    return vae


def load_pipeline(config):
    use_fp32()
    pipe = infer.load_pipeline(
        config, device="npu:0", vae_loader=load_vae, trust_remote_code=True
    )
    update_mask = pipe.model._update_causal_mask

    def causal_mask(*args, **kwargs):
        mask = update_mask(*args, **kwargs)
        if mask is None:
            return None
        # NextStep only unmasks fully padded rows for CUDA SDPA.
        return AttentionMaskConverter._unmask_unattended(
            mask, torch.finfo(mask.dtype).min
        )

    pipe.model._update_causal_mask = causal_mask
    return pipe


def token_noise(seed, count):
    """Each 64-value draw advances all 64 Philox threads by one counter."""
    values = np.empty((count, 64), dtype=np.float32)
    for start in range(0, count, 2048):
        block = values[start : start + 2048]
        threads = np.broadcast_to(np.arange(64, dtype=np.uint64), block.shape)
        offsets = np.arange(start, start + len(block), dtype=np.uint64)[:, None]
        x, y, _, _ = philox_words(seed, threads, offsets)
        block[:] = normal(x.astype(np.float32), y.astype(np.float32))
    return torch.from_numpy(values).bfloat16()


def edit(pipe, request, sampling):
    from models import heads

    height, width = sampling["hw"]
    tokens = height * width // pipe.down_factor**2
    count = tokens * (1 + sampling["num_sampling_steps"])
    noise = token_noise(request["seed"], count).to(pipe.device)
    index = 0

    def draw(shape, noise_repeat, device, dtype):
        nonlocal index
        if tuple(shape) != (1, 64) or noise_repeat != 1 or dtype != noise.dtype:
            raise ValueError("Expected one BF16 noise vector per NextStep token")
        if index == count or torch.device(device) != noise.device:
            raise ValueError("Unexpected NextStep noise request")
        index += 1
        return noise[index - 1 : index]

    with patch.object(heads, "randn_tensor", draw):
        infer.edit(pipe, request, sampling)
    if index != count:
        raise RuntimeError(f"NextStep used {index} of {count} noise vectors")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(infer.__file__).with_name("config.json"), __doc__)

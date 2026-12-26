"""Generate 33-frame NOVA landscape clips on MLU590."""

import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.nova_d48w1024_osp480.noise import NovaNoise, mask_order
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config, pool):
    from diffusers.schedulers import scheduling_ddpm

    from tianyi.models.nova_d48w1024_osp480.infer import load_nova

    pipe = load_nova(config)
    transformer = pipe.transformer
    mask = transformer.mask_embed
    get_mask = mask.get_pred_mask
    denoise = transformer.denoise
    randn = scheduling_ddpm.randn_tensor
    noise = NovaNoise()
    draws = 1 + config["sampling"]["num_diffusion_steps"]
    pending = None
    counter = 0

    def predict_mask(num_preds):
        nonlocal pending, counter
        seed = mask.generator.initial_seed()
        if mask.pred_ids is None:
            # The token order consumes the first draw and is shared by all frames.
            torch.empty_like(mask.mask).uniform_(generator=mask.generator)
            order = mask_order(seed, mask.mask.numel())
            mask.pred_ids = torch.from_numpy(order).to(mask.mask.device)
            counter = 1
        pending = pool.submit(noise.normals, seed, counter, draws)
        counter += draws
        return get_mask(num_preds)

    def denoise_tokens(z, x, guidance_scaler, generator=None, pred_ids=None):
        batch = torch.from_numpy(pending.result()).to(x.device)
        x.copy_(batch[0])
        steps = iter(batch[1:])

        def draw_step(*args, **kwargs):
            # Advance the native generator before substituting the matching A100 draw.
            randn(*args, **kwargs)
            return next(steps)

        with patch.object(scheduling_ddpm, "randn_tensor", draw_step):
            return denoise(z, x, guidance_scaler, generator, pred_ids)

    mask.get_pred_mask = predict_mask
    transformer.denoise = denoise_tokens
    return pipe


if __name__ == "__main__":
    for backend in (
        "deepspeed",
        "flash_attn",
        "peft",
        "transformer_engine",
        "xformers",
    ):
        sys.modules[backend] = None
    torch.set_num_threads(8)
    set_precision()
    with ThreadPoolExecutor(max_workers=1) as pool:
        run_cli(
            partial(load_pipeline, pool=pool),
            Path(__file__).resolve().parents[3]
            / "models/nova_d48w1024_osp480/config.json",
            resident_device="mlu:0",
            generator_device="mlu:0",
            flat_frames=True,
        )

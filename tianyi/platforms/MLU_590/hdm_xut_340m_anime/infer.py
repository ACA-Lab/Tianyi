"""Generate anime images with HDM XUT on MLU590."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch as patch_module

import torch
from torch.nn.functional import interpolate

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.hdm_xut_340m_anime.tread import TreadStream

CONFIG = Path(__file__).resolve().parents[3] / "models/hdm_xut_340m_anime/config.json"


def resize_position_map(value, size, *, mode, antialias):
    if value.device.type == "mlu" and value.dtype == torch.float16 and antialias:
        # CNNL does not implement FP16 bilinear antialias for this position map.
        resized = interpolate(
            value.to(device="cpu", dtype=torch.float32),
            size,
            mode=mode,
            antialias=antialias,
        )
        return resized.to(device=value.device, dtype=value.dtype)
    return interpolate(value, size, mode=mode, antialias=antialias)


def load_pipeline(config):
    import xut.env
    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
    from huggingface_hub import snapshot_download
    from transformers import Qwen2Tokenizer, Qwen3Config, Qwen3ForCausalLM

    from tianyi.models.hdm_xut_340m_anime.infer import (
        load_state,
        support_empty_conditioning,
    )

    xut.env.TORCH_COMPILE = False
    from hdm import XUDiTConditionModel
    from hdm.pipeline import HDMXUTPipeline
    from xut.modules import patch

    patch.F = SimpleNamespace(interpolate=resize_position_map)
    torch.backends.mlu.matmul.allow_tf32 = False
    root = Path(snapshot_download(**config["checkpoint"]))
    architecture = json.loads((root / "transformer/config.json").read_text())
    transformer = load_state(
        XUDiTConditionModel(
            **{
                key: value
                for key, value in architecture.items()
                if not key.startswith("_")
            }
        ),
        root / "transformer/diffusion_pytorch_model.safetensors",
    )
    text_config = json.loads((root / "text_encoder/config.json").read_text())
    text = load_state(
        Qwen3ForCausalLM(Qwen3Config.from_dict(text_config)),
        root / "text_encoder/model.safetensors",
    )
    vae_config = json.loads((root / "vae/config.json").read_text())
    vae = load_state(
        AutoencoderKL.from_config(vae_config),
        root / "vae/diffusion_pytorch_model.safetensors",
    )
    tokenizer = Qwen2Tokenizer.from_pretrained(
        root / "tokenizer", local_files_only=True
    )
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        root / "scheduler", local_files_only=True
    )
    support_empty_conditioning(text.model)
    pipe = HDMXUTPipeline(transformer, text.model, tokenizer, vae, scheduler).to(
        "mlu:0"
    )
    vae.to(torch.float32)
    vae.register_to_config(force_upcast=False)
    decode = vae.decode

    def decode_fp32(latents, *args, **kwargs):
        return decode(latents.to(vae.post_quant_conv.weight.dtype), *args, **kwargs)

    vae.decode = decode_fp32
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    from xut import xut

    from tianyi.models.hdm_xut_340m_anime.infer import generate as generate_image

    # The noise generator is per request. TREAD consumes one continuous
    # stream over the batch, starting with the first request's seed.
    if not hasattr(pipe, "tread_stream"):
        pipe.tread_stream = TreadStream(seed)
    with patch_module.object(xut, "torch", pipe.tread_stream):
        return generate_image(pipe, prompt, seed=seed, **sampling)


def main():
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)


if __name__ == "__main__":
    main()

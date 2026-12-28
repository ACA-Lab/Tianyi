"""Generate 1024-pixel images with Lumina-Next T2I on one 910B."""

import argparse
from functools import partial
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from lumina_next_t2i import models
from lumina_next_t2i.utils.cli import inference
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

from tianyi.models.lumina_next import load_pipeline
from tianyi.models.lumina_next_t2i import infer
from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


def causal_mask(module, args, kwargs):
    # Gemma uses right padding for the prompt and the empty CFG condition.
    valid = kwargs["attention_mask"].cpu().bool()
    length = valid.shape[1]
    keep = torch.ones(length, length, dtype=torch.bool).tril() & valid[:, None, None, :]
    mask = torch.where(keep, 0.0, torch.finfo(torch.bfloat16).min)
    kwargs["attention_mask"] = mask.to(device=module.device, dtype=torch.bfloat16)
    return args, kwargs


def upcast_input(module, args):
    return (args[0].float(),)


def load_components(checkpoint, encoder, vae_path, device="npu:0"):
    checkpoint = Path(checkpoint)
    with torch.serialization.safe_globals([argparse.Namespace]):
        args = torch.load(
            checkpoint / "model_args.pth", map_location="cpu", weights_only=True
        )

    text_encoder = AutoModel.from_pretrained(encoder, torch_dtype=torch.bfloat16).to(
        device
    )
    text_encoder.register_forward_pre_hook(causal_mask, with_kwargs=True)
    tokenizer = AutoTokenizer.from_pretrained(encoder)
    tokenizer.padding_side = "right"
    vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch.float32).to(device)
    for layer in vae.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.register_forward_pre_hook(upcast_input)

    with torch.device("meta"):
        transformer = getattr(models, args.model)(
            qk_norm=args.qk_norm, cap_feat_dim=text_encoder.config.hidden_size
        )
    # Compute the 64 × 64 patch grid on CPU before transferring its real components.
    transformer.freqs_cis = transformer.precompute_freqs_cis(72, 64)
    state = load_file(checkpoint / "consolidated.00-of-01.safetensors")
    transformer.load_state_dict(state, assign=True)
    del state
    transformer.to(device=device, dtype=torch.bfloat16)
    return vae, transformer, text_encoder, tokenizer, args


def generate(pipe, prompt, *, seed, generator_device, **sampling):
    return generate_image(pipe, prompt, seed=seed, generator_device="cpu", **sampling)


def main(config, description, noise):
    use_fp32()
    load = partial(
        load_pipeline, loader=load_components, sample=partial(inference, noise=noise)
    )
    run_cli(load, config, description, generate=generate)


if __name__ == "__main__":
    main(
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        partial(draw_noise, fused_angle=True),
    )

"""Generate images with Nucleus-Image on an 80 GiB MLU590."""

import sys
from functools import wraps
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.precision import set_precision

group_layout = {}


def grouped_mm(values, weights, *, offs):
    if offs is not group_layout.get("offsets"):
        starts = torch.cat((offs.new_zeros(1), offs[:-1]))
        counts = offs - starts
        tokens = values.shape[0]
        experts = weights.shape[0]
        if int(offs[-1]) != tokens:
            raise ValueError("Nucleus expert offsets must cover every token")
        ids = torch.repeat_interleave(
            torch.arange(experts, device=values.device),
            counts.long(),
            output_size=tokens,
        )
        slots = torch.arange(tokens, device=values.device) - starts[ids]
        group_layout.update(offsets=offs, ids=ids, slots=slots, width=int(counts.max()))

    ids, slots = group_layout["ids"], group_layout["slots"]
    padded = values.new_zeros(
        (weights.shape[0], group_layout["width"], values.shape[-1])
    )
    padded[ids, slots] = values
    return torch.bmm(padded, weights)[ids, slots]


def real_rotary(x, freqs_cis, use_real=True, use_real_unbind_dim=-1):
    cosine, sine = (part.unsqueeze(1).float() for part in freqs_cis)
    real, imaginary = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    return (
        torch.stack(
            (real * cosine - imaginary * sine, real * sine + imaginary * cosine),
            dim=-1,
        )
        .flatten(3)
        .to(x.dtype)
    )


def install_rope(transformer, module):
    original = transformer.pos_embed.forward

    def cpu_frequencies(video_fhw, device=None, max_txt_seq_len=None):
        frequencies = original(video_fhw, device=None, max_txt_seq_len=max_txt_seq_len)
        return tuple(
            (value.real.to(device or "cpu"), value.imag.to(device or "cpu"))
            for value in frequencies
        )

    transformer.pos_embed.forward = cpu_frequencies
    module._apply_rotary_emb_nucleus = real_rotary


def scope_text_cache(transformer):
    original = transformer.forward

    @wraps(original)
    def forward(*args, **kwargs):
        encoder = kwargs["encoder_hidden_states"]
        key = str((id(encoder), encoder.data_ptr(), tuple(encoder.shape)))
        with transformer.cache_context(key):
            return original(*args, **kwargs)

    transformer.forward = forward


def load_pipeline(config):
    from diffusers import TextKVCacheConfig
    from diffusers.models.transformers import transformer_nucleusmoe_image

    from tianyi.models.nucleus_image.infer import load_checkpoint

    set_precision()
    F.grouped_mm = grouped_mm
    pipe = load_checkpoint(config)
    pipe.transformer.enable_cache(TextKVCacheConfig())
    install_rope(pipe.transformer, transformer_nucleusmoe_image)
    for component in (pipe.text_encoder, pipe.transformer, pipe.vae):
        component.to("mlu:0")
    scope_text_cache(pipe.transformer)
    return pipe


def generate(pipe, prompt, **sampling):
    try:
        return generate_image(pipe, prompt, **sampling)
    finally:
        pipe.transformer._reset_stateful_cache()
        group_layout.clear()


def main():
    for module in ("xformers", "transformer_engine", "mistral_common"):
        sys.modules[module] = None
    config = Path(__file__).resolve().parents[3] / "models/nucleus_image/config.json"
    run_cli(
        load_pipeline,
        config,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()

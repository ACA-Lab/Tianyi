"""Generate Animov 512x clips on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.animov_512x import infer
from tianyi.models.video_diffusion import run_cli, write_rounded_video


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    encoder = pipe.text_encoder
    encoder.set_attn_implementation("eager")
    length = encoder.config.max_position_embeddings
    mask = torch.full(
        (length, length), torch.finfo(encoder.dtype).min, dtype=encoder.dtype
    ).triu(1)[None, None]

    # CLIP's first token must not depend on later tokens on C500.
    def causal_mask(module, args, kwargs):
        kwargs["causal_attention_mask"] = mask.to(encoder.device)
        return args, kwargs

    for layer in encoder.text_model.encoder.layers:
        layer.self_attn.register_forward_pre_hook(causal_mask, with_kwargs=True)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )

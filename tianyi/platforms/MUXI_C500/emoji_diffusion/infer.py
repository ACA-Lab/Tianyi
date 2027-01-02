"""Generate emoji-style images on MetaX C500."""

from functools import partial
from pathlib import Path

from torch.nn import functional as F

from tianyi.models.emoji_diffusion import infer
from tianyi.platforms.MUXI_C500._sd15_projections import load_tiled_pipeline


def causal_attention(attn, hidden_states, **kwargs):
    # CLIP uses a triangular mask for fixed-length text inputs.
    batch, length, width = hidden_states.shape

    def split(projection):
        values = projection(hidden_states)
        return values.view(batch, length, attn.num_heads, attn.head_dim).transpose(1, 2)

    output = F.scaled_dot_product_attention(
        split(attn.q_proj),
        split(attn.k_proj),
        split(attn.v_proj),
        is_causal=True,
        scale=attn.scale,
    )
    output = output.transpose(1, 2).reshape(batch, length, width)
    return attn.out_proj(output), None


def load_pipeline(config):
    pipe = load_tiled_pipeline(config)
    for block in pipe.text_encoder.text_model.encoder.layers:
        block.self_attn.forward = partial(causal_attention, block.self_attn)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)

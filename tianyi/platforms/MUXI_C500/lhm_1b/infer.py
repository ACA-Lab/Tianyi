"""Run the native LHM-1B reconstruction on MetaX C500."""

from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional

from tianyi.models.lhm import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/lhm_1b/config.json"


def chunked_attention(query, key, value, attn_mask=None, **kwargs):
    outputs = []
    for start in range(0, query.shape[-2], 1024):
        stop = start + 1024
        mask = attn_mask
        if mask is not None and mask.shape[-2] != 1:
            mask = mask[..., start:stop, :]
        outputs.append(
            functional.scaled_dot_product_attention(
                query[..., start:stop, :], key, value, attn_mask=mask, **kwargs
            )
        )
    return torch.cat(outputs, dim=-2)


class JointAttention:
    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None
    ):
        batch_size, sequence_length, _ = hidden_states.shape
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
        head_dim = key.shape[-1] // attn.heads

        def split_heads(tensor, norm=None):
            tensor = tensor.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            return norm(tensor) if norm is not None else tensor

        query = split_heads(query, attn.norm_q)
        key = split_heads(key, attn.norm_k)
        value = split_heads(value)
        if encoder_hidden_states is not None:
            context = encoder_hidden_states
            query = torch.cat(
                [query, split_heads(attn.add_q_proj(context), attn.norm_added_q)], dim=2
            )
            key = torch.cat(
                [key, split_heads(attn.add_k_proj(context), attn.norm_added_k)], dim=2
            )
            value = torch.cat([value, split_heads(attn.add_v_proj(context))], dim=2)

        output = chunked_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        output = output.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        output = output.to(query.dtype)
        if encoder_hidden_states is not None:
            output, context = output[:, :sequence_length], output[:, sequence_length:]
            if not attn.context_pre_only:
                context = attn.to_add_out(context)
        output = attn.to_out[1](attn.to_out[0](output))
        return (output, context) if encoder_hidden_states is not None else output


def main(config=CONFIG):
    from LHM.models import transformer_dit

    # Partition query rows while each row still attends to every key and value.
    transformer_dit.F = SimpleNamespace(scaled_dot_product_attention=chunked_attention)
    transformer_dit.JointAttnProcessor2_0 = JointAttention
    run_cli(config)


if __name__ == "__main__":
    main()

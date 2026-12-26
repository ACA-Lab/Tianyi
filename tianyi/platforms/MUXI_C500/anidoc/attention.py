"""Use PyTorch SDPA with the head layout of AniDoc's xFormers processor."""

import torch.nn.functional as F
from diffusers.models.attention_processor import USE_PEFT_BACKEND


class AniDocAttention:
    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        scale=1.0,
    ):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        shape = hidden_states.shape
        if len(shape) == 4:
            hidden_states = hidden_states.flatten(2).transpose(1, 2)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(
                1, 2
            )
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(
                encoder_hidden_states
            )

        args = () if USE_PEFT_BACKEND else (scale,)

        def project(layer, states):
            return (
                attn.head_to_batch_dim(layer(states, *args)).contiguous().unsqueeze(1)
            )

        q = project(attn.to_q, hidden_states)
        k = project(attn.to_k, encoder_hidden_states)
        v = project(attn.to_v, encoder_hidden_states)
        mask = attn.prepare_attention_mask(attention_mask, k.size(2), shape[0])
        if mask is not None:
            mask = mask.expand(-1, q.size(2), -1).unsqueeze(1)
        result = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, scale=attn.scale
        )
        result = attn.batch_to_head_dim(result.squeeze(1))
        result = attn.to_out[1](attn.to_out[0](result, *args))
        if len(shape) == 4:
            result = result.transpose(1, 2).reshape(shape)
        if attn.residual_connection:
            result = result + residual
        return result / attn.rescale_output_factor

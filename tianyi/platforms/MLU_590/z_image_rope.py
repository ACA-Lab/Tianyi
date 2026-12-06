"""Use the original Z-Image rotary frequencies with real tensors on MLU."""

import torch
from diffusers.models.transformers import transformer_z_image as zimg

_PRECOMPUTE_COMPLEX = zimg.RopeEmbedder.precompute_freqs_cis


def precompute_freqs_cis(dim, end, theta=256.0):
    # Exact upstream CPU frequency construction, represented by two FP32 lanes.
    return [
        torch.view_as_real(v).contiguous() for v in _PRECOMPUTE_COMPLEX(dim, end, theta)
    ]


def rope_call(self, ids):
    assert ids.ndim == 2 and ids.shape[-1] == len(self.axes_dims)
    device = ids.device
    if self.freqs_cis is None:
        self.freqs_cis = precompute_freqs_cis(
            self.axes_dims, self.axes_lens, theta=self.theta
        )
        self.freqs_cis = [item.to(device) for item in self.freqs_cis]
    elif self.freqs_cis[0].device != device:
        self.freqs_cis = [item.to(device) for item in self.freqs_cis]
    return torch.cat(
        [freqs[ids[:, i]] for i, freqs in enumerate(self.freqs_cis)], dim=-2
    )


def apply_rotary_emb(x_in, freqs_cis):
    # (a+ib)(c+id) = (ac-bd)+i(ad+bc), entirely on the MLU.
    x = x_in.float().reshape(*x_in.shape[:-1], -1, 2)
    freqs = freqs_cis.unsqueeze(2)
    real = x[..., 0] * freqs[..., 0] - x[..., 1] * freqs[..., 1]
    imag = x[..., 0] * freqs[..., 1] + x[..., 1] * freqs[..., 0]
    return torch.stack((real, imag), dim=-1).flatten(3).to(x_in.dtype)


def attention_call(
    self,
    attn,
    hidden_states,
    encoder_hidden_states=None,
    attention_mask=None,
    freqs_cis=None,
):
    query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
    key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
    value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
    if attn.norm_q is not None:
        query = attn.norm_q(query)
    if attn.norm_k is not None:
        key = attn.norm_k(key)
    if freqs_cis is not None:
        query = apply_rotary_emb(query, freqs_cis)
        key = apply_rotary_emb(key, freqs_cis)
    dtype = query.dtype
    if attention_mask is not None and attention_mask.ndim == 2:
        attention_mask = attention_mask[:, None, None, :]
    hidden_states = (
        zimg.dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        .flatten(2, 3)
        .to(dtype)
    )
    output = attn.to_out[0](hidden_states)
    if len(attn.to_out) > 1:
        output = attn.to_out[1](output)
    return output


def install():
    zimg.RopeEmbedder.precompute_freqs_cis = staticmethod(precompute_freqs_cis)
    zimg.RopeEmbedder.__call__ = rope_call
    zimg.ZSingleStreamAttnProcessor.__call__ = attention_call

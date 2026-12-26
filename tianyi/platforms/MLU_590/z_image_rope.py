"""Use the original Z-Image rotary frequencies with real tensors on MLU."""

from functools import partial, partialmethod

import torch
from diffusers.models.transformers import transformer_z_image as zimg

_PRECOMPUTE_COMPLEX = zimg.RopeEmbedder.precompute_freqs_cis


def precompute_freqs_cis(dim, end, theta=256.0, *, original=_PRECOMPUTE_COMPLEX):
    # Exact upstream CPU frequency construction, represented by two FP32 lanes.
    return [torch.view_as_real(v).contiguous() for v in original(dim, end, theta)]


def precompute_angles(dim, end, theta):
    with torch.device("cpu"):
        return [
            torch.outer(
                torch.arange(length, dtype=torch.float64),
                1.0
                / (theta ** (torch.arange(0, width, 2, dtype=torch.float64) / width)),
            ).float()
            for width, length in zip(dim, end)
        ]


def rope_call(
    self, ids, *, angles_on_device=False, precompute_pairs=precompute_freqs_cis
):
    assert ids.ndim == 2 and ids.shape[-1] == len(self.axes_dims)
    device = ids.device
    if self.freqs_cis is None:
        precompute = precompute_angles if angles_on_device else precompute_pairs
        self.freqs_cis = precompute(self.axes_dims, self.axes_lens, theta=self.theta)
        self.freqs_cis = [item.to(device) for item in self.freqs_cis]
    elif self.freqs_cis[0].device != device:
        self.freqs_cis = [item.to(device) for item in self.freqs_cis]
    freqs = [freq[ids[:, i]] for i, freq in enumerate(self.freqs_cis)]
    if angles_on_device:
        freqs = [torch.stack((angle.cos(), angle.sin()), dim=-1) for angle in freqs]
    return torch.cat(freqs, dim=-2)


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
    *,
    rotate=apply_rotary_emb,
):
    query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
    key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
    value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
    if attn.norm_q is not None:
        query = attn.norm_q(query)
    if attn.norm_k is not None:
        key = attn.norm_k(key)
    if freqs_cis is not None:
        query = rotate(query, freqs_cis)
        key = rotate(key, freqs_cis)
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


def install(*, angles_on_device=False, module=zimg):
    precompute_pairs = precompute_freqs_cis
    if module is not zimg:
        precompute_pairs = partial(
            precompute_freqs_cis, original=module.RopeEmbedder.precompute_freqs_cis
        )
    module.RopeEmbedder.precompute_freqs_cis = staticmethod(precompute_pairs)
    module.RopeEmbedder.__call__ = partialmethod(
        rope_call, angles_on_device=angles_on_device, precompute_pairs=precompute_pairs
    )
    module.ZSingleStreamAttnProcessor.__call__ = attention_call


def rotate_on_cpu(states, frequencies):
    pairs = states.cpu().float().reshape(*states.shape[:-1], -1, 2)
    rotated = torch.view_as_complex(pairs) * frequencies.unsqueeze(2)
    return torch.view_as_real(rotated).flatten(3).to(states.dtype).to(states.device)


def install_complex_cpu():
    rope = zimg.RopeEmbedder
    original_lookup = rope.__call__

    def lookup(self, ids):
        return original_lookup(self, ids.cpu())

    rope.__call__ = lookup
    zimg.ZSingleStreamAttnProcessor.__call__ = partialmethod(
        attention_call, rotate=rotate_on_cpu
    )

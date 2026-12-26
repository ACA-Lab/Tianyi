"""Forward-only Flax equivalents for the fixed Transformers 4.51.3 BART."""

from types import MethodType

import torch
from transformers.models.bart.modeling_bart import BartAttention


class Gelu(torch.nn.Module):
    def forward(self, x):
        # jax.nn.gelu(..., approximate=False) rounds the argument and erfc.
        return (0.5 * x) * torch.erfc((-x * 0.70703125).float()).half()


def norm(self, x):
    x = x.float()
    mu = x.mean(-1, keepdim=True)
    var = ((x * x).mean(-1, keepdim=True) - mu * mu).clamp_min(0)
    return ((x - mu) * (torch.rsqrt(var + 1e-5) * self.weight) + self.bias).half()


def attention(
    self,
    hidden_states,
    key_value_states=None,
    past_key_value=None,
    attention_mask=None,
    layer_head_mask=None,
    output_attentions=False,
):
    assert layer_head_mask is None and not output_attentions and not self.training
    b, t, c = hidden_states.shape
    q = self._shape(self.q_proj(hidden_states) * self.scaling, t, b)
    if key_value_states is not None and past_key_value is not None:
        k, v = past_key_value
    else:
        x = hidden_states if key_value_states is None else key_value_states
        k = self._shape(self.k_proj(x), -1, b)
        v = self._shape(self.v_proj(x), -1, b)
        if past_key_value is not None:
            k = torch.cat((past_key_value[0], k), dim=2)
            v = torch.cat((past_key_value[1], v), dim=2)
    s = q @ k.transpose(-1, -2)
    if attention_mask is not None:
        s = s + attention_mask
    e = (s - s.amax(-1, keepdim=True)).exp()
    probs = e / e.float().sum(-1, keepdim=True).half()
    y = (probs @ v).transpose(1, 2).reshape(b, t, c)
    return self.out_proj(y), None, (k, v) if self.is_decoder else None


def prepare(bart):
    for layer in bart.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            assert layer.eps == 1e-5
            layer.forward = MethodType(norm, layer)
        elif isinstance(layer, BartAttention):
            layer.forward = MethodType(attention, layer)
        elif isinstance(layer, (torch.nn.Linear, torch.nn.Embedding)):
            layer.half()
        elif hasattr(layer, "activation_fn"):
            layer.activation_fn = Gelu()
    bart.final_logits_bias = bart.final_logits_bias.half()
    return bart.eval().to(device="npu:0")

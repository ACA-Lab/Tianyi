"""Route SCAIL Wan self-attention through MLU fused SDPA."""

import sys
from contextvars import ContextVar
from functools import wraps

import torch

SCAIL_ATTENTION = ContextVar("scail_attention", default=False)
BACKEND = torch.nn.attention.SDPBackend


def native_attention(q, k, v, **options):
    select = torch.ops.aten._fused_sdp_choice.default
    selected = select(q, k, v, **options)
    if selected == BACKEND.MATH.value and (
        not q.is_contiguous() or not k.is_contiguous()
    ):
        q, k = q.contiguous(), k.contiguous()
    elif selected != BACKEND.OVERRIDEABLE.value:
        raise RuntimeError(f"SCAIL cannot use MLU fused SDPA: {selected}")

    backend = torch.backends.mlu
    math = backend.math_sdp_enabled()
    backend.enable_math_sdp(False)
    try:
        if select(q, k, v, **options) != BACKEND.OVERRIDEABLE.value:
            raise RuntimeError("SCAIL requires MLU fused SDPA")
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, **options)
    finally:
        backend.enable_math_sdp(math)


def install_attention(model_type, admits, kernel=native_attention):
    import comfy.ops
    from comfy.ldm.wan.model import WanSelfAttention

    init = model_type.__init__
    forward = WanSelfAttention.forward
    attention = comfy.ops.scaled_dot_product_attention

    @wraps(init)
    def init_scail(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if type(self) is model_type:
            for block in self.blocks:
                if type(block.self_attn) is WanSelfAttention:
                    block.self_attn.scail_attention = True

    @wraps(forward)
    def forward_scail(self, x, *args, **kwargs):
        if x.device.type != "mlu" or not getattr(self, "scail_attention", False):
            return forward(self, x, *args, **kwargs)
        scope = SCAIL_ATTENTION.set(True)
        try:
            return forward(self, x, *args, **kwargs)
        finally:
            SCAIL_ATTENTION.reset(scope)

    @wraps(attention)
    def sdpa(q, k, v, **options):
        if SCAIL_ATTENTION.get() and admits(q, k, v, options):
            return kernel(q, k, v, **options)
        return attention(q, k, v, **options)

    model_type.__init__ = init_scail
    WanSelfAttention.forward = forward_scail
    comfy.ops.scaled_dot_product_attention = sdpa


def load_eager_kitchen():
    # The optional Triton backend initializes a CUDA driver.
    sys.modules["triton"] = None
    try:
        import comfy_kitchen  # noqa: F401
    finally:
        del sys.modules["triton"]

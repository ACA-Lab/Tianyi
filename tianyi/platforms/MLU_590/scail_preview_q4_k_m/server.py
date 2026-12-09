"""Use native MLU fused attention in the SCAIL Preview Wan blocks."""

import runpy
import sys
from contextvars import ContextVar
from functools import wraps

import torch
import torch_mlu  # noqa: F401

from tianyi.models.comfy_video import COMFY

PREVIEW_ATTENTION = ContextVar("preview_attention", default=False)
BACKEND = torch.nn.attention.SDPBackend


def native_attention(q, k, v, **options):
    select = torch.ops.aten._fused_sdp_choice.default
    selected = select(q, k, v, **options)
    if selected == BACKEND.MATH.value and (
        not q.is_contiguous() or not k.is_contiguous()
    ):
        q, k = q.contiguous(), k.contiguous()
    elif selected != BACKEND.OVERRIDEABLE.value:
        raise RuntimeError(f"SCAIL Preview cannot use MLU fused SDPA: {selected}")

    backend = torch.backends.mlu
    math = backend.math_sdp_enabled()
    backend.enable_math_sdp(False)
    try:
        if select(q, k, v, **options) != BACKEND.OVERRIDEABLE.value:
            raise RuntimeError("SCAIL Preview requires MLU fused SDPA")
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, **options)
    finally:
        backend.enable_math_sdp(math)


def install_attention():
    import comfy.ops
    from comfy.ldm.wan.model import SCAILWanModel, WanSelfAttention

    init = SCAILWanModel.__init__
    forward = WanSelfAttention.forward
    attention = comfy.ops.scaled_dot_product_attention

    @wraps(init)
    def init_preview(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if type(self) is SCAILWanModel:
            for block in self.blocks:
                if type(block.self_attn) is WanSelfAttention:
                    block.self_attn.preview_attention = True

    @wraps(forward)
    def forward_preview(self, x, *args, **kwargs):
        if x.device.type != "mlu" or not getattr(self, "preview_attention", False):
            return forward(self, x, *args, **kwargs)
        scope = PREVIEW_ATTENTION.set(True)
        try:
            return forward(self, x, *args, **kwargs)
        finally:
            PREVIEW_ATTENTION.reset(scope)

    @wraps(attention)
    def sdpa(q, k, v, **options):
        if PREVIEW_ATTENTION.get():
            return native_attention(q, k, v, **options)
        return attention(q, k, v, **options)

    SCAILWanModel.__init__ = init_preview
    WanSelfAttention.forward = forward_preview
    comfy.ops.scaled_dot_product_attention = sdpa


def main():
    main_path = COMFY / "main.py"
    sys.argv[0] = str(main_path)
    sys.path.insert(0, str(COMFY))

    # Comfy Kitchen's optional Triton backend initializes a CUDA driver.
    sys.modules["triton"] = None
    try:
        import comfy_kitchen  # noqa: F401
    finally:
        del sys.modules["triton"]

    import comfy.options

    comfy.options.enable_args_parsing()
    install_attention()
    runpy.run_path(str(main_path), run_name="__main__")


if __name__ == "__main__":
    main()

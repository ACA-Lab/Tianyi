"""Select the Vantage SCAIL-2 MLU attention and SAM 3.1 resize paths."""

import runpy
import sys
from functools import wraps

import torch
import torch.nn.functional as F
import torch_mlu  # noqa: F401

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.scail_attention import (
    install_attention,
    load_eager_kitchen,
)


class TrackerFunctional:
    def __getattr__(self, name):
        return getattr(F, name)

    def interpolate(self, image, *args, **kwargs):
        if (
            image.device.type == "mlu"
            and image.dtype == torch.float16
            and kwargs.get("antialias")
        ):
            return F.interpolate(image.float(), *args, **kwargs).to(image.dtype)
        return F.interpolate(image, *args, **kwargs)


def admits(q, k, v, options):
    if (
        options.get("attn_mask") is None
        and "scale" not in options
        and not options.get("enable_gqa", False)
        and all(
            tensor.shape == (2, 40, 21952, 128)
            and tensor.dtype == torch.float16
            and tensor.device == q.device
            and tensor.storage_offset() == 0
            for tensor in (q, k, v)
        )
    ):
        return True
    score_bytes = q.shape[0] * q.shape[1] * q.shape[-2] * k.shape[-2] * q.element_size()
    if score_bytes >= 16 * 1024**3:
        raise RuntimeError(
            f"Unsupported SCAIL-2 attention geometry: {q.shape}, {k.shape}"
        )
    return False


def native_sdpa(q, k, v, **options):
    q, k = q.contiguous(), k.contiguous()
    with torch.backends.mlu.sdp_kernel(
        enable_flash=True,
        enable_math=False,
        enable_mem_efficient=False,
        enable_cudnn=False,
    ):
        selected = torch.ops.aten._fused_sdp_choice.default(q, k, v, **options)
        if selected != torch.nn.attention.SDPBackend.OVERRIDEABLE.value:
            raise RuntimeError("Vantage SCAIL-2 requires MLU fused SDPA")
        return F.scaled_dot_product_attention(q, k, v, **options)


def main():
    main_path = COMFY / "main.py"
    sys.argv[0] = str(main_path)
    sys.path.insert(0, str(COMFY))
    load_eager_kitchen()

    import comfy.options

    comfy.options.enable_args_parsing()
    from comfy import model_management
    from comfy.ldm.sam3 import tracker
    from comfy.ldm.wan.model import SCAIL2WanModel

    original = model_management.should_use_bf16

    @wraps(original)
    def should_use_bf16(device=None, *args, **kwargs):
        target = device if device is not None else model_management.get_torch_device()
        if torch.device(target).type == "mlu":
            return torch.mlu.is_bf16_supported()
        return original(device, *args, **kwargs)

    model_management.should_use_bf16 = should_use_bf16
    tracker.F = TrackerFunctional()
    install_attention(SCAIL2WanModel, admits, native_sdpa)
    runpy.run_path(str(main_path), run_name="__main__")


if __name__ == "__main__":
    main()

"""Start the native Krea 2 Turbo GGUF graph on MLU590."""

from functools import wraps

import torch

from tianyi.platforms.MLU_590.comfy_krea import install_er_sde_cpu_schedule
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    torch.set_num_threads(8)
    install_er_sde_cpu_schedule()
    native_to = torch.Tensor.to
    float_dtypes = {torch.float16, torch.bfloat16, torch.float32, torch.float64}

    @wraps(native_to)
    def tensor_to(tensor, *args, **kwargs):
        if tensor.device.type != "mlu" or tensor.dtype != torch.float8_e4m3fn:
            return native_to(tensor, *args, **kwargs)

        device = kwargs.get("device")
        dtype = kwargs.get("dtype")
        transfer = args[1:]
        if args:
            first = args[0]
            if isinstance(first, torch.dtype):
                dtype = first
            elif torch.is_tensor(first):
                device, dtype = first.device, first.dtype
            else:
                device = first
                if transfer and isinstance(transfer[0], torch.dtype):
                    dtype = transfer[0]
                    transfer = transfer[1:]

        if dtype not in float_dtypes:
            return native_to(tensor, *args, **kwargs)

        # Keep the original scale multiplication and linear operations on MLU.
        raw = native_to(tensor, device="cpu", non_blocking=False)
        decoded = native_to(raw, dtype=dtype)
        options = {
            key: kwargs[key]
            for key in ("non_blocking", "copy", "memory_format")
            if key in kwargs
        }
        options.update(zip(("non_blocking", "copy"), transfer))
        target = tensor.device if device is None else device
        return native_to(decoded, device=target, **options)

    torch.Tensor.to = tensor_to


if __name__ == "__main__":
    run(prepare)

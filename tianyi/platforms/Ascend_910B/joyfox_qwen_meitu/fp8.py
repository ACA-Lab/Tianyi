import torch

from tianyi.platforms.Ascend_910B.comfy_quantization import fp8_table


def cast(value, dtype):
    from comfy.ops import QuantizedTensor

    if (
        value.device.type != "npu"
        or value.dtype != torch.float8_e4m3fn
        or isinstance(value, QuantizedTensor)
        or dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return value.to(dtype=dtype)
    table = fp8_table(value.dtype, dtype, value.device)
    return torch.nn.functional.embedding(value.view(torch.uint8).int(), table).squeeze(
        -1
    )


def install_writeback():
    import comfy.float as rounding
    from comfy_kitchen.backends.eager.quantization import stochastic_rounding_fp8

    def writeback(value, rng, dtype):
        if value.device.type != "npu":
            return stochastic_rounding_fp8(value, rng, dtype)
        # Keep ComfyUI's random bytes. NPU rounding changes some LoRA weights.
        rounded = stochastic_rounding_fp8(value.cpu(), rng.cpu(), dtype)
        return rounded.view(torch.uint8).to(value.device).view(dtype)

    rounding._ck_stochastic_rounding_fp8 = writeback

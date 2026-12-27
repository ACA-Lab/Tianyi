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

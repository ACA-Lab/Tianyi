"""INT8 Fast's dynamic activation quantization for Wan2.2."""

import torch


def linear(x, weight, weight_scale, bias, compute_dtype):
    if torch.backends.mlu.matmul.allow_tf32:
        raise RuntimeError("INT8 accumulation requires full FP32 matmul")

    scale = (x.abs().amax(dim=1).float() / 127).clamp_min(1e-30).unsqueeze(1)
    rows = (x.float() / scale).round().clamp(-128, 127).to(torch.int8)

    # At most 1024 * 128**2 per dot product, exactly representable in FP32.
    acc = torch.zeros((x.size(0), weight.size(0)), device=x.device, dtype=torch.int32)
    for start in range(0, x.size(1), 1024):
        left = rows[:, start : start + 1024].float()
        right = weight[:, start : start + 1024].float()
        acc.add_((left @ right.T).to(torch.int32))

    weight_scale = torch.as_tensor(weight_scale, dtype=torch.float32, device=x.device)
    output = acc.float() * (scale * weight_scale.reshape(1, -1))
    if bias is not None:
        output.add_(bias.float())
    return output.to(compute_dtype)

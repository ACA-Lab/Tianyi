"""INT8 Fast's large-row projection for the ConvRot checkpoint."""

import torch


@torch.no_grad()
def linear(x, weight, weight_scale, bias, compute_dtype):
    if weight.dtype != torch.int8 or compute_dtype != torch.bfloat16:
        raise TypeError("10Eros expects INT8 weights and BF16 output")
    if torch.backends.mlu.matmul.allow_tf32:
        raise RuntimeError("The INT8 dot product requires FP32 matmul")

    values = x.float()
    scale = (values.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-30)
    quantized = (values / scale).round().clamp(-128, 127).to(torch.int8)

    # Each 512-term sum is bounded by 512 * 128**2, exactly representable in FP32.
    acc = torch.zeros((x.shape[0], weight.shape[0]), dtype=torch.int32, device=x.device)
    for start in range(0, x.shape[1], 512):
        left = quantized[:, start : start + 512].float()
        right = weight[:, start : start + 512].T.float()
        acc.add_((left @ right).to(torch.int32))

    # The Triton kernel multiplies the two scales before applying the bias.
    weight_scale = torch.as_tensor(weight_scale, device=x.device, dtype=torch.float32)
    output = acc.float() * (scale * weight_scale.reshape(1, -1))
    if bias is not None:
        output.add_(bias.float())
    return output.to(compute_dtype)

"""FP32 separable half-pixel triangle filter for the original antialiased ray resize."""

import torch


def _weights(n, k, x):
    scale = n / k
    support = max(1.0, scale)
    center = (torch.arange(k, device=x.device, dtype=torch.float32) + 0.5) * scale - 0.5
    src = torch.arange(n, device=x.device, dtype=torch.float32)
    weights = (1.0 - (src[None, :] - center[:, None]).abs() / support).clamp_min_(0)
    return weights / weights.sum(dim=1, keepdim=True)


def resize_rays(x, size):
    h, w = x.shape[-2:]
    if x.ndim != 4 or x.shape[1] != 6 or h != w or not isinstance(size, int):
        raise ValueError("unexpected shape in the frozen square ray downsampling call")
    if torch._C._dispatch_has_kernel_for_dispatch_key(
        "aten::_upsample_bilinear2d_aa", "PrivateUse1"
    ):
        from torchvision.transforms.functional import resize

        return resize(x, size)
    kernel = _weights(h, size, x)
    return (kernel @ x.float() @ kernel.T).to(x.dtype)

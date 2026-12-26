"""TensorFlow resize kernels for MAXIM on MLU."""

import torch
from torch import nn


def weights(source, target, device, dtype):
    scale = target / source
    kernel_scale = min(1.0, scale)
    positions = torch.arange(target, device=device, dtype=dtype)
    centers = (positions + 0.5) / scale - 0.5
    samples = torch.arange(source, device=device, dtype=dtype)
    distance = (centers[:, None] - samples[None, :]).abs()
    matrix = (1.0 - distance * kernel_scale).clamp_min(0.0)
    return matrix / matrix.sum(dim=1, keepdim=True)


class MLUTriangleResize(nn.Module):
    """Antialiased separable resize, entirely on the input tensor's MLU."""

    def forward(self, value, roi=None, scales=None, sizes=None):
        if value.device.type != "mlu" or value.dim() != 4:
            raise RuntimeError("MAXIM resize input must be NCHW on MLU")
        if sizes is None or scales is not None:
            raise RuntimeError("MAXIM resize expects ONNX target sizes only")
        target = sizes.tolist()
        n, c, height, width = value.shape
        if target[:2] != [n, c]:
            raise RuntimeError("MAXIM resize cannot alter batch or channels")
        out_h, out_w = target[2:]
        if out_h == height and out_w == width:
            return value
        h_matrix = weights(height, out_h, value.device, value.dtype)
        w_matrix = weights(width, out_w, value.device, value.dtype)
        # Each matrix multiplication is performed by torch_mlu. The small
        # weight matrices are also constructed on MLU from shape metadata.
        horizontal = value.permute(0, 1, 3, 2).reshape(-1, height)
        horizontal = horizontal @ h_matrix.T
        horizontal = horizontal.reshape(n, c, width, out_h).permute(0, 1, 3, 2)
        result = horizontal.reshape(-1, width) @ w_matrix.T
        return result.reshape(n, c, out_h, out_w)


class TfHalfPixelNearestResize(nn.Module):
    def forward(self, value, roi=None, scales=None, sizes=None):
        if (
            value.device.type != "mlu"
            or value.dtype != torch.float32
            or value.dim() != 4
        ):
            raise RuntimeError((value.device, value.dtype, value.shape))
        n, c, in_h, in_w = value.shape
        if sizes is not None and sizes.numel() != 0:
            target = [int(item) for item in sizes.detach().cpu().tolist()]
            if target[:2] != [n, c]:
                raise RuntimeError(target)
            out_h, out_w = target[2:]
        elif scales is not None and scales.numel() != 0:
            scale = [float(item) for item in scales.detach().cpu().tolist()]
            if scale[:2] != [1.0, 1.0] or len(scale) != 4:
                raise RuntimeError(scale)
            out_h = int(in_h * scale[2])
            out_w = int(in_w * scale[3])
        else:
            raise RuntimeError("MAXIM Resize expects sizes or scales")
        if (out_h, out_w) == (in_h, in_w):
            return value
        # ONNX tf_half_pixel_for_nn nearest + floor:
        # floor((out_index + 0.5) * input_size / output_size).
        h = torch.div(
            (torch.arange(out_h, device=value.device, dtype=torch.float32) + 0.5)
            * in_h,
            out_h,
            rounding_mode="floor",
        ).to(torch.long)
        w = torch.div(
            (torch.arange(out_w, device=value.device, dtype=torch.float32) + 0.5)
            * in_w,
            out_w,
            rounding_mode="floor",
        ).to(torch.long)
        return value.index_select(2, h).index_select(3, w)

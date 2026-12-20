from functools import lru_cache
from struct import pack, unpack

import torch
from torchvision.transforms import InterpolationMode, Resize


def _f32(number):
    return unpack("=f", pack("=f", number))[0]


@lru_cache(maxsize=16)
def _cpu_tables(input_size, output_size):
    # These tables depend only on tensor sizes, never on its values.
    scale = _f32(input_size / output_size)
    support = max(1.0, scale)
    inv_scale = _f32(1.0 / support)
    rows = []
    for i in range(output_size):
        center = _f32(scale * (i + 0.5))
        first = max(0, int(_f32(_f32(center - support) + 0.5)))
        stop = min(input_size, int(_f32(_f32(center + support) + 0.5)))
        delta = _f32(first - center)
        weights = []
        total = 0.0
        for offset in range(stop - first):
            distance = _f32(_f32(_f32(offset + delta) + 0.5) * inv_scale)
            weight = max(0.0, _f32(1.0 - abs(distance)))
            weights.append(weight)
            total = _f32(total + weight)
        rows.append(
            [
                (first + offset, _f32(weight / total))
                for offset, weight in enumerate(weights)
            ]
        )

    taps = max(map(len, rows))
    index_rows = []
    weight_rows = []
    valid_rows = []
    for tap in range(taps):
        present = [tap < len(row) for row in rows]
        index_rows.append([row[tap][0] if ok else 0 for row, ok in zip(rows, present)])
        weight_rows.append(
            [row[tap][1] if ok else 0.0 for row, ok in zip(rows, present)]
        )
        valid_rows.append(
            None
            if all(present)
            else torch.tensor(present, dtype=torch.bool, device="cpu")
        )
    return (
        torch.tensor(index_rows, dtype=torch.int32, device="cpu"),
        torch.tensor(weight_rows, dtype=torch.float32, device="cpu"),
        tuple(valid_rows),
    )


def _device_tables(input_size, output_size, device):
    indices, weights, valid = _cpu_tables(input_size, output_size)
    return (
        indices.to(device),
        weights.to(device),
        tuple(mask.to(device) if mask is not None else None for mask in valid),
    )


def _resize_axis(image, axis, tables):
    indices, weights, valid = tables
    shape = [1, 1, 1, 1]
    shape[axis] = indices.shape[1]
    result = None
    for index, weight, mask in zip(indices.unbind(), weights.unbind(), valid):
        term = image.index_select(axis, index) * weight.reshape(shape)
        if result is None:
            result = term
        else:
            updated = result + term
            result = (
                updated
                if mask is None
                else torch.where(mask.reshape(shape), updated, result)
            )
    return result


def dino_bilinear_aa(image, size):
    """Bilinear AA, align_corners=False, for the NCHW floating DINO forward."""
    if image.ndim != 4 or image.dtype not in (torch.float16, torch.float32):
        raise ValueError("DINO resize requires FP16 or FP32 NCHW input")
    height, width = image.shape[-2:]
    out_height, out_width = size
    if not all(0 < side < 2**23 for side in (height, width, out_height, out_width)):
        raise ValueError(
            "DINO resize requires positive spatial sizes in the FP32 index range"
        )
    if (height, width) == (out_height, out_width):
        return image

    horizontal = _device_tables(width, out_width, image.device)
    vertical = (
        horizontal
        if (width, out_width) == (height, out_height)
        else _device_tables(height, out_height, image.device)
    )
    # torchvision Tensor Resize promotes FP16 to FP32, then casts back once.
    intermediate = _resize_axis(image.to(torch.float32), 3, horizontal)
    return _resize_axis(intermediate, 2, vertical).to(image.dtype)


SOURCE_SHAPE = (6, 3, 768, 768)
DESTINATION = (512, 512)


def _is_mlu(image):
    return image.device.type == "mlu"


def resize_stage3_pose(image, original):
    if (
        _is_mlu(image)
        and image.shape == SOURCE_SHAPE
        and image.dtype == torch.float32
        and type(original) is Resize
        and tuple(original.size) == DESTINATION
        and original.interpolation is InterpolationMode.BILINEAR
        and original.antialias is True
        and original.max_size is None
    ):
        result = dino_bilinear_aa(image, original.size)
        layout = (
            torch.channels_last
            if image.is_contiguous(memory_format=torch.channels_last)
            else torch.contiguous_format
        )
        return result.contiguous(memory_format=layout)
    return original(image)


def select_rgb_background(mask, color):
    if (
        color.ndim != 4
        or color.shape[-1] != 3
        or color.dtype != torch.float32
        or mask.shape != (*color.shape[:-1], 1)
        or mask.dtype != torch.bool
        or mask.device != color.device
    ):
        raise ValueError(
            "Expected same-device bool [B,H,W,1] mask and FP32 [B,H,W,3] RGB"
        )
    compact_mask = mask.contiguous()
    predicate = torch.cat(
        (compact_mask, compact_mask, compact_mask), dim=-1
    ).contiguous()
    rgb = color.contiguous()
    background = torch.zeros_like(rgb)
    return torch.where(predicate, rgb, background)

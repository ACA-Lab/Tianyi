"""MLU kernels for TurboDiffusion's block-scaled INT8 weights and FastNorm."""

import ctypes

import torch

_library = ctypes.CDLL("/opt/tianyi/turbodiffusion/exact_int8.so")
_launch_int8 = _library.tianyi_int8_matmul
_launch_int8.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
_launch_int8.restype = ctypes.c_int

SCALE_BLOCK = 128
TOKEN_CHUNK = 512


def _split_digits(source, rows, columns):
    if source.shape != (rows, columns):
        padded = source.new_zeros((rows, columns))
        padded[: source.shape[0], : source.shape[1]].copy_(source)
        source = padded
    values = source.to(torch.int16)
    high = torch.bitwise_right_shift(values + 136, 4) - 8
    low = values - high * 16
    return high.to(torch.int8).contiguous(), low.to(torch.int8).contiguous()


def _int8_dot(left, right):
    rows, inner = left.shape
    columns = right.shape[0]
    tile_rows = (rows + 63) // 64 * 64
    tile_columns = (columns + 63) // 64 * 64
    tile_inner = (inner + 255) // 256 * 256
    left_hi, left_lo = _split_digits(left, tile_rows, tile_inner)
    right_hi, right_lo = _split_digits(right, tile_columns, tile_inner)
    output = left.new_empty((tile_rows, tile_columns), dtype=torch.int32)
    stream = torch.mlu.current_stream(left.device).mlu_stream
    status = _launch_int8(
        output.data_ptr(),
        left_hi.data_ptr(),
        left_lo.data_ptr(),
        right_hi.data_ptr(),
        right_lo.data_ptr(),
        tile_rows,
        tile_columns,
        tile_inner,
        int(stream),
    )
    if status:
        raise RuntimeError(f"MLU INT8 matmul launch failed with status {status}")
    return output[:rows, :columns]


def quantize_int8(activations):
    rows, columns = activations.shape
    row_blocks = (rows + SCALE_BLOCK - 1) // SCALE_BLOCK
    column_blocks = (columns + SCALE_BLOCK - 1) // SCALE_BLOCK
    padded = activations.new_zeros(
        (row_blocks * SCALE_BLOCK, column_blocks * SCALE_BLOCK), dtype=torch.float32
    )
    padded[:rows, :columns] = activations.float()
    tiles = padded.view(row_blocks, SCALE_BLOCK, column_blocks, SCALE_BLOCK)
    peak = tiles.abs().amax(dim=(1, 3)).clamp_min(1e-8)
    quantized = (tiles * (128.0 / peak)[:, None, :, None]).round().clamp(-128, 127)
    quantized = quantized.to(torch.int8).reshape(padded.shape)
    return quantized[:rows, :columns].contiguous(), peak / 128.0


def gemm_int8(activations, activation_scales, weights, weight_scales, output):
    rows, hidden = activations.shape
    columns = weights.shape[0]
    if hidden % SCALE_BLOCK or hidden != weights.shape[1]:
        raise ValueError("INT8 activations and weights must use complete scale blocks")
    accumulated = activations.new_zeros((rows, columns), dtype=torch.float32)
    for block in range(hidden // SCALE_BLOCK):
        start = block * SCALE_BLOCK
        group = slice(start, start + SCALE_BLOCK)
        product = _int8_dot(
            activations[:, group].contiguous(), weights[:, group].contiguous()
        )
        row_scales = activation_scales[:, block].repeat_interleave(SCALE_BLOCK)[:rows]
        col_scales = weight_scales[:, block].repeat_interleave(SCALE_BLOCK)[:columns]
        scales = row_scales[:, None] * col_scales[None, :]
        accumulated = torch.addcmul(accumulated, product.float(), scales)
    output.copy_(accumulated.to(output.dtype))


def linear_token_chunks(linear, inputs, weights, scales):
    flat = inputs.reshape(-1, inputs.shape[-1])
    output = inputs.new_empty((flat.shape[0], weights.shape[0]))
    for start in range(0, flat.shape[0], TOKEN_CHUNK):
        rows = slice(start, start + TOKEN_CHUNK)
        output[rows].copy_(linear(flat[rows], weights, scales))
    return output.reshape(*inputs.shape[:-1], weights.shape[0])


def norm_rows(norm, inputs):
    # Keep each hidden row intact and keep the Triton launch within its grid limit.
    row_limit = 8191
    rows = inputs.numel() // inputs.shape[-1]
    if inputs.ndim not in (2, 3) or rows <= row_limit:
        return norm(inputs)
    flat = inputs.view(rows, inputs.shape[-1])
    output = inputs.new_empty(flat.shape)
    for start in range(0, rows, row_limit):
        group = slice(start, start + row_limit)
        output[group].copy_(norm(flat[group]))
    return output.view(inputs.shape)


def rotary_fp32(inputs, cos, sin):
    output = torch.empty_like(inputs)
    for start in range(0, inputs.shape[1], TOKEN_CHUNK):
        rows = slice(start, start + TOKEN_CHUNK)
        even = inputs[:, rows, :, 0::2]
        odd = inputs[:, rows, :, 1::2]
        c = cos[None, rows, None, :]
        s = sin[None, rows, None, :]
        output[:, rows, :, 0::2] = even * c - odd * s
        output[:, rows, :, 1::2] = even * s + odd * c
    return output

"""GGML Q4_0 matmul and dequantization on MLU."""

import torch
import triton
import triton.language as tl


@triton.jit
def _q8_1_float_stats(raw, amax, MMQ: tl.constexpr):
    if MMQ:
        lane = tl.arange(0, 8)
        pos = lane * 4
        total = tl.gather(raw, pos, 0) + tl.gather(raw, pos + 1, 0)
        total = total + tl.gather(raw, pos + 2, 0)
        total = total + tl.gather(raw, pos + 3, 0)
        for stride in tl.static_range(2, -1, -1):
            total = total + tl.gather(total, lane ^ (1 << stride), 0)
        maximum = tl.where(amax > 0.0, amax, 1.0)
        inverse_scale = 127.0 / maximum
        scale = tl.where(amax > 0.0, 1.0 / inverse_scale, 0.0)
        normalized = raw * inverse_scale
    else:
        lane = tl.arange(0, 32)
        total = raw
        for stride in tl.static_range(4, -1, -1):
            total = total + tl.gather(total, lane ^ (1 << stride), 0)
        scale = amax / 127.0
        normalized = raw / tl.where(amax > 0.0, scale, 1.0)
    return normalized, scale, tl.sum(tl.where(lane == 0, total, 0.0), 0)


@triton.jit(do_not_specialize=["block_start"])
def _q8_1_quantize(x, quantized, stats, MMQ: tl.constexpr, block_start=0):
    row = tl.program_id(0) + block_start
    lane = tl.arange(0, 32)
    raw = tl.load(x + row * 32 + lane)
    amax = tl.max(tl.abs(raw), 0)
    normalized, scale, total = _q8_1_float_stats(raw, amax, MMQ)

    magnitude = tl.abs(normalized)
    floor = tl.floor(magnitude)
    rounded = floor + (magnitude - floor >= 0.5).to(tl.float32)
    signed = tl.where(normalized < 0.0, -rounded, rounded).to(tl.int8)
    tl.store(quantized + row * 32 + lane, signed)
    tl.store(stats + row * 2, scale)
    tl.store(stats + row * 2 + 1, total)


@triton.jit
def _scaled_reduction(nibble, activation, scale_q4, scale_q8, fsum, MMQ: tl.constexpr):
    lane = tl.arange(0, 32)
    if MMQ:
        # Ampere MMQ's MMA tile sees already-centered signed Q4 data.
        dot = tl.sum((nibble[:, None, :] - 8) * activation[None, :, :], axis=2)
        result = dot.to(tl.float32) * scale_q4[:, None] * scale_q8[None, :]
    else:
        # MMVQ handles two groups of eight packed bytes per Q4 block.
        product = nibble[:, None, :] * activation[None, :, :]
        low_group = (lane[None, None, :] % 16) < 8
        left = tl.sum(tl.where(low_group, product, 0), axis=2).to(tl.float32)
        right = tl.sum(tl.where(low_group, 0, product), axis=2).to(tl.float32)
        offset = 4.0 * fsum[None, :]
        result = (left * scale_q8[None, :] - offset) * scale_q4[:, None]
        result = result + (right * scale_q8[None, :] - offset) * scale_q4[:, None]
    return result


@triton.jit
def _copy_q4_0_f32(packed, output):
    block = tl.program_id(0)
    lane = tl.arange(0, 32)
    src = block * 18
    low = tl.load(packed + src).to(tl.uint16)
    high = tl.load(packed + src + 1).to(tl.uint16)
    scale = (low | (high << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    byte = tl.load(packed + src + 2 + lane % 16)
    nibble = tl.where(lane < 16, byte & 15, byte >> 4)
    value = (nibble.to(tl.float32) - 8.0) * scale
    tl.store(output + block * 32 + lane, value)


def copy_q4_0_f32(weights, output):
    """Use the original Q4_0 CPY dequantization on the existing device buffers."""
    if (
        weights.device.type != "mlu"
        or weights.device != output.device
        or weights.dtype != torch.uint8
        or output.dtype != torch.float32
        or weights.ndim != 2
        or weights.shape[1] != 18
        or output.shape != (weights.shape[0], 32)
        or not weights.is_contiguous()
        or not output.is_contiguous()
    ):
        raise ValueError("expected contiguous Q4_0 blocks and FP32 output on one MLU")
    blocks = weights.shape[0]
    if not 0 < blocks <= 65535:
        raise ValueError("Q4_0 copy grid is outside the verified range")
    _copy_q4_0_f32[(blocks,)](weights, output, num_warps=1, enable_fp_fusion=False)


@triton.jit
def _q4_matmul_2d(
    weights,
    q8,
    q8_stats,
    output,
    weight_rows,
    tokens,
    GROUPS: tl.constexpr,
    MMQ: tl.constexpr,
):
    rows = tl.program_id(0) * 8 + tl.arange(0, 8)
    cols = tl.program_id(1) * 8 + tl.arange(0, 8)
    lane = tl.arange(0, 32)
    total = tl.zeros((8, 8), tl.float32)
    for group in range(GROUPS):
        block_w = (rows.to(tl.int64) * GROUPS + group) * 18
        block_x = cols.to(tl.int64) * GROUPS + group
        first = tl.load(weights + block_w, rows < weight_rows, 0).to(tl.uint16)
        second = tl.load(weights + block_w + 1, rows < weight_rows, 0).to(tl.uint16)
        scale_w = (first | (second << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        scale_x = tl.load(q8_stats + block_x * 2, cols < tokens, 0.0).to(tl.float32)
        fsum = tl.load(q8_stats + block_x * 2 + 1, cols < tokens, 0.0).to(tl.float32)
        packed = tl.load(
            weights + block_w[:, None] + 2 + lane[None, :] % 16,
            rows[:, None] < weight_rows,
            0,
        )
        nibble = tl.where(lane[None, :] < 16, packed & 15, (packed >> 4) & 15).to(
            tl.int32
        )
        activation = tl.load(
            q8 + block_x[:, None] * 32 + lane[None, :],
            cols[:, None] < tokens,
            0,
        ).to(tl.int32)
        total += _scaled_reduction(nibble, activation, scale_w, scale_x, fsum, MMQ)
    tl.store(
        output + cols[None, :].to(tl.int64) * weight_rows + rows[:, None],
        total,
        (rows[:, None] < weight_rows) & (cols[None, :] < tokens),
    )


def mul_mat_q4_0(weights, activations, output, *, mmq):
    """Multiply Q4_0 blocks by activations using the selected MMQ or MMVQ kernel."""
    if weights.dtype != torch.uint8 or activations.dtype != torch.float32:
        raise ValueError("expected packed Q4_0 bytes and FP32 activations")
    if not (
        weights.device == activations.device == output.device
        and weights.device.type == "mlu"
    ):
        raise ValueError("expected one common MLU device")
    if (
        weights.ndim != 3
        or weights.shape[-1] != 18
        or activations.ndim != 2
        or not weights.is_contiguous()
        or not output.is_contiguous()
    ):
        raise ValueError(
            "expected a contiguous [rows, groups, 18] weight and output matrix"
        )
    rows, groups, _ = weights.shape
    tokens, width = activations.shape
    if not (rows and groups and tokens and width == groups * 32):
        raise ValueError("activation width must match the GGML 32-value block count")
    if output.shape != (tokens, rows) or output.dtype != torch.float32:
        raise ValueError("output must be FP32 [tokens, weight rows]")
    blocks = tokens * groups
    # Keep the source kernel's signed 32-bit addressing for 32 values per block.
    if blocks > (1 << 26):
        raise ValueError("Q8_1 block addresses exceed the source kernel's index range")
    q8 = activations.new_empty((blocks, 32), dtype=torch.int8)
    stats = activations.new_empty((blocks, 2), dtype=torch.float16)
    contiguous = activations.contiguous()
    # Pinned MLU checks grid.x * num_warps against 65535.
    grid_limit = 65535
    for start in range(0, blocks, grid_limit):
        _q8_1_quantize[(min(grid_limit, blocks - start),)](
            contiguous,
            q8,
            stats,
            mmq,
            start,
            num_warps=1,
            enable_fp_fusion=False,
        )
    _q4_matmul_2d[(triton.cdiv(rows, 8), triton.cdiv(tokens, 8))](
        weights,
        q8,
        stats,
        output,
        rows,
        tokens,
        groups,
        mmq,
    )

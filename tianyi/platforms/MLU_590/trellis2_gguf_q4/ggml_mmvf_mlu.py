"""MLU port of the Ampere MMVF half-input convolution branch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mmvf_f16(
    matrix,
    vector,
    output,
    rows,
    WIDTH: tl.constexpr,
    THREADS: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    BLOCK_START: tl.constexpr = 0,
):
    row = (tl.program_id(0) + BLOCK_START) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    lane = tl.arange(0, THREADS)
    live = (row[:, None] < rows) & (lane[None, :] * 2 < WIDTH)
    address = row[:, None].to(tl.int64) * WIDTH + lane[None, :] * 2
    x_even = tl.load(matrix + address, live, 0.0)
    x_odd = tl.load(matrix + address + 1, live, 0.0)
    y_even = tl.load(vector + lane * 2, lane * 2 < WIDTH, 0.0).to(tl.float16)
    y_odd = tl.load(vector + lane * 2 + 1, lane * 2 < WIDTH, 0.0).to(tl.float16)
    # For these widths, the source CUDA launch gives each lane at most one pair.
    prod_even = (x_even.to(tl.float32) * y_even[None, :].to(tl.float32)).to(tl.float16)
    prod_odd = (x_odd.to(tl.float32) * y_odd[None, :].to(tl.float32)).to(tl.float16)
    pair = prod_even.to(tl.float32) + prod_odd.to(tl.float32)
    for shift in tl.static_range(4, -1, -1):
        peer = tl.broadcast_to((lane ^ (1 << shift))[None, :], (ROW_BLOCK, THREADS))
        pair += tl.gather(pair, peer, axis=1)
    if THREADS == 128:
        warp_roots = tl.broadcast_to((tl.arange(0, 4) * 32)[None, :], (ROW_BLOCK, 4))
        warps = tl.gather(pair, warp_roots, axis=1)
        warp_lane = tl.arange(0, 4)
        for shift in tl.static_range(1, -1, -1):
            peer = tl.broadcast_to((warp_lane ^ (1 << shift))[None, :], (ROW_BLOCK, 4))
            warps += tl.gather(warps, peer, axis=1)
        value = tl.gather(warps, tl.full((ROW_BLOCK, 1), 0, tl.int32), axis=1)
    else:
        value = tl.gather(pair, tl.full((ROW_BLOCK, 1), 0, tl.int32), axis=1)
    tl.store(output + row, tl.reshape(value, (ROW_BLOCK,)), row < rows)


def mul_mat_vec_f16(matrix, vector, output):
    """Use source half products and source FP32 warp reductions on MLU."""
    if (
        matrix.device.type != "mlu"
        or matrix.device != vector.device
        or matrix.device != output.device
        or matrix.dtype != torch.float16
        or vector.dtype != torch.float32
        or output.dtype != torch.float32
    ):
        raise ValueError(
            "MMVF requires MLU-resident F16 input, FP32 vector and FP32 output"
        )
    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[1] not in (16, 64, 240)
        or vector.shape != (matrix.shape[1],)
        or output.shape != (matrix.shape[0],)
        or not all(t.is_contiguous() for t in (matrix, vector, output))
    ):
        raise ValueError(
            "unsupported layout for the original single-column convolution"
        )
    rows, width = matrix.shape
    threads = 128 if width == 240 else 32
    row_block = 8
    # The pinned MLU launcher checks grid.x * num_warps against 65535.
    grid_limit = 65535
    blocks = triton.cdiv(rows, row_block)
    for start in range(0, blocks, grid_limit):
        _mmvf_f16[(min(grid_limit, blocks - start),)](
            matrix,
            vector,
            output,
            rows,
            width,
            threads,
            row_block,
            BLOCK_START=start,
            num_warps=1,
            enable_fp_fusion=False,
        )

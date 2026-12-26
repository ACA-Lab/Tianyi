"""Match the Ampere attention partitions for FP16 MMA and BF16 vector kernels."""

import torch
import triton
import triton.language as tl


def ampere_segments(query_count, key_count, heads, max_active_blocks):
    """Return each query/head tile's KV intervals as assigned by source Stream-K."""
    if (
        query_count <= 1
        or key_count <= 0
        or key_count % 256
        or heads <= 0
        or max_active_blocks <= 0
    ):
        raise ValueError("expected the padded, equal-head Ampere MMA branch")
    qtile = next(
        width for width in (8, 16, 32, 64) if query_count <= width or width == 64
    )
    ktile = 128 if qtile == 8 else 64
    qtiles = triton.cdiv(query_count, qtile)
    output_tiles = heads * qtiles
    key_tiles = key_count // ktile
    total_work = key_tiles * output_tiles
    waves = triton.cdiv(output_tiles, max_active_blocks)
    efficiency = 100 * output_tiles // (waves * max_active_blocks)
    blocks = output_tiles
    if efficiency < 75:
        exact_blocks = min(max_active_blocks, total_work)
        rounded_blocks = (exact_blocks // output_tiles) * output_tiles
        efficiency_loss = 100 * (exact_blocks - rounded_blocks) // exact_blocks
        blocks = (
            rounded_blocks if rounded_blocks and efficiency_loss <= 5 else exact_blocks
        )
    assignments = [[] for _ in range(output_tiles)]
    for block in range(blocks):
        start = block * total_work // blocks
        stop = (block + 1) * total_work // blocks
        while start < stop:
            output_tile, k0 = divmod(start, key_tiles)
            end = min(stop, (output_tile + 1) * key_tiles)
            assignments[output_tile].append((k0, k0 + end - start))
            start = end
    return qtile, ktile, assignments


@triton.jit
def _mma_partial(
    query,
    key,
    value,
    pad_mask,
    head,
    qpos,
    query_count,
    key_count,
    tile_begin,
    tile_end,
    scale_f32,
    QUERY_TILE: tl.constexpr,
    KEY_TILE: tl.constexpr,
):
    channels = tl.arange(0, 128)
    key_offset = tl.arange(0, KEY_TILE)
    q = tl.load(
        query + (head * query_count + qpos[:, None]) * 128 + channels[None, :],
        qpos[:, None] < query_count,
        0.0,
    ).to(tl.float16)
    scale = (tl.zeros((), tl.float32) + scale_f32).to(tl.float16)
    q = (q.to(tl.float32) * scale.to(tl.float32)).to(tl.float16)
    running_max = tl.full((QUERY_TILE,), -1.7014117331926443e38, tl.float32)
    rowsum = tl.zeros((QUERY_TILE,), tl.float32)
    accum = tl.zeros((QUERY_TILE, 128), tl.float32)

    for tile in range(tile_begin, tile_end):
        kpos = tile * KEY_TILE + key_offset
        offset = (head * key_count + kpos[:, None]) * 128 + channels[None, :]
        k = tl.load(key + offset).to(tl.float16)
        v = tl.load(value + offset).to(tl.float16)
        mask = tl.load(
            pad_mask + qpos[:, None] * key_count + kpos[None, :],
            qpos[:, None] < query_count,
            -30000.0,
        ).to(tl.float32)
        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) + mask
        max_new = tl.maximum(running_max, tl.max(scores + 2.0793, axis=1))
        prob = tl.exp(scores - max_new[:, None])
        correction = running_max - max_new
        prior_scale = tl.where(correction >= -20.0, tl.exp(correction), 0.0)
        rowsum = rowsum * prior_scale + tl.sum(prob, axis=1)
        accum = tl.dot(
            prob.to(tl.float16), v, accum * prior_scale[:, None], out_dtype=tl.float32
        )
        running_max = max_new

    return accum, running_max, rowsum


@triton.jit
def _scan_kv_mask(mask, caps, key_count, Q_TILE: tl.constexpr):
    qt = tl.program_id(0)
    qs = qt * Q_TILE + tl.arange(0, Q_TILE)
    ks = tl.arange(0, 256)
    cap = key_count
    scanning = cap > 0
    while scanning:
        values = tl.load(
            mask + qs[:, None].to(tl.int64) * key_count + (cap - 256 + ks)[None, :]
        )
        all_inf = tl.min(
            tl.min((tl.abs(values.to(tl.float32)) == float("inf")).to(tl.int32), 1), 0
        )
        cap -= all_inf * 256
        scanning = (cap > 0) & (all_inf != 0)
    tl.store(caps + qt, cap)


@triton.jit
def _mma_scheduled(
    query,
    key,
    value,
    mask,
    schedule,
    caps,
    numerator,
    maximum,
    rowsum,
    query_count,
    key_count,
    qtiles,
    scale,
    Q_TILE: tl.constexpr,
    KEY_TILE: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    SCAN: tl.constexpr,
):
    part = tl.program_id(0)
    dst = tl.load(schedule + 3 * part)
    begin = tl.load(schedule + 3 * part + 1)
    end = tl.load(schedule + 3 * part + 2)
    query_tile = dst % qtiles
    head = dst // qtiles
    if SCAN:
        end = tl.minimum(end, tl.load(caps + query_tile) // KEY_TILE)
    local = tl.program_id(1) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    qpos = query_tile * Q_TILE + local
    base = (part * Q_TILE + local).to(tl.int64)
    val, max_val, sum_val = _mma_partial(
        query,
        key,
        value,
        mask,
        head,
        qpos,
        query_count,
        key_count,
        begin,
        end,
        scale,
        ROW_BLOCK,
        KEY_TILE,
    )
    channels = tl.arange(0, 128)
    tl.store(numerator + base[:, None] * 128 + channels[None, :], val)
    tl.store(maximum + base, max_val)
    tl.store(rowsum + base, sum_val)


@triton.jit
def _mma_merge(
    numerator,
    maxima,
    rowsums,
    offsets,
    output,
    qtiles,
    query_count,
    heads,
    Q_TILE: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    dst = tl.program_id(0)
    local = tl.program_id(1) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    channels = tl.arange(0, 128)
    start = tl.load(offsets + dst)
    item = tl.load(offsets + dst + 1) - 1
    base = (item * Q_TILE + local).to(tl.int64)
    max_val = tl.load(maxima + base)
    rowsum = tl.load(rowsums + base)
    value = tl.load(numerator + base[:, None] * 128 + channels[None, :])
    item -= 1
    while item >= start:
        base = (item * Q_TILE + local).to(tl.int64)
        max_add = tl.load(maxima + base)
        next_max = tl.maximum(max_val, max_add)
        diff_value = max_val - next_max
        diff_add = max_add - next_max
        scale = tl.where(diff_value >= -20.0, tl.exp(diff_value), 0.0)
        scale_add = tl.where(diff_add >= -20.0, tl.exp(diff_add), 0.0)
        value_add = tl.load(numerator + base[:, None] * 128 + channels[None, :])
        rowsum_add = tl.load(rowsums + base)
        value = scale[:, None] * value + scale_add[:, None] * value_add
        rowsum = scale * rowsum + scale_add * rowsum_add
        max_val = next_max
        item -= 1
    qpos = dst % qtiles * Q_TILE + local
    row = (qpos * heads + dst // qtiles).to(tl.int64)
    tl.store(
        output + row[:, None] * 128 + channels[None, :],
        value / rowsum[:, None],
        qpos[:, None] < query_count,
    )


def ampere_vec_parts(key_count, heads, sm_count=108, blocks_per_sm=3):
    ntiles = key_count // 128
    best = min(blocks_per_sm, ntiles)
    best_efficiency = 0
    best_waves = 0
    capacity = blocks_per_sm * sm_count
    for candidate in range(best, ntiles + 1):
        blocks = heads * candidate
        waves = triton.cdiv(blocks, capacity)
        efficiency = (100 * blocks) // (waves * capacity)
        if best_efficiency >= 95 and waves > best_waves:
            break
        if efficiency > best_efficiency:
            best, best_efficiency, best_waves = candidate, efficiency, waves
    return best


@triton.jit
def _vec_partial(q, k, v, mask, values, maxima, rowsums, key_count, parts, scale):
    part = tl.program_id(0)
    head = tl.program_id(1)
    qloc = tl.arange(0, 128)
    lanes = tl.arange(0, 8)
    keys = tl.arange(0, 128)
    warp = tl.arange(0, 4)
    warp_lane = tl.arange(0, 32)
    vgroup = tl.arange(0, 16)
    _warps_of_group = tl.broadcast_to((vgroup // 4)[:, None], (16, 128))
    max_val = tl.full((4, 32), -1.7014117331926443e38, tl.float32)
    sum_val = tl.zeros((4, 32), tl.float32)
    vk = tl.zeros((16, 128), tl.float32)
    hbase = head.to(tl.int64) * key_count * 128
    for tile in range(part, key_count // 128, parts):
        key_base = tile * 128
        dots = tl.zeros((128, 8), tl.float32)
        for channel in tl.static_range(16):
            d = (channel // 8) * 64 + lanes * 8 + channel % 8
            q_channel = tl.load(q + head * 128 + d) * scale
            k_channel = tl.load(
                k + hbase + (key_base + keys[:, None]) * 128 + d[None, :]
            ).to(tl.float32)
            dots = tl.fma(k_channel, q_channel[None, :], dots)
        for shift in tl.static_range(2, -1, -1):
            peers = tl.broadcast_to((lanes ^ (1 << shift))[None, :], (128, 8))
            dots += tl.gather(dots, peers, axis=1)
        score = tl.reshape(
            tl.gather(dots, tl.full((128, 1), 0, tl.int32), axis=1), (4, 32)
        )
        score += tl.reshape(tl.load(mask + key_base + keys).to(tl.float32), (4, 32))
        new_max = tl.maximum(max_val, tl.max(score + 2.0793, axis=1)[:, None])
        correction = tl.exp(max_val - new_max)
        prob = tl.exp(score - new_max)
        sum_val = tl.fma(sum_val, correction, prob)
        flat_correction = tl.reshape(
            tl.gather(correction, tl.full((4, 1), 0, tl.int32), axis=1), (4,)
        )
        vk *= tl.gather(flat_correction, vgroup // 4, axis=0)[:, None]
        flat_prob = tl.reshape(prob, (128,))
        for sub in tl.static_range(8):
            key_id = (vgroup // 4) * 32 + sub * 4 + (vgroup % 4)
            v_row = tl.load(
                v + hbase + (key_base + key_id[:, None]) * 128 + qloc[None, :]
            ).to(tl.float32)
            vk = tl.fma(v_row, tl.gather(flat_prob, key_id, axis=0)[:, None], vk)
        max_val = new_max

    common_max = tl.max(tl.max(max_val, axis=1), axis=0)
    warp_correction = tl.exp(max_val - common_max)
    sum_val *= warp_correction
    for shift in tl.static_range(4, -1, -1):
        peers = tl.broadcast_to((warp_lane ^ (1 << shift))[None, :], (4, 32))
        sum_val += tl.gather(sum_val, peers, axis=1)
    totals = tl.reshape(tl.gather(sum_val, tl.full((4, 1), 0, tl.int32), axis=1), (4,))
    for shift in tl.static_range(1, -1, -1):
        totals += tl.gather(totals, warp ^ (1 << shift), axis=0)
    wc = tl.reshape(
        tl.gather(warp_correction, tl.full((4, 1), 0, tl.int32), axis=1), (4,)
    )
    vk *= tl.gather(wc, vgroup // 4, axis=0)[:, None]
    result = tl.zeros((1, 128), tl.float32)
    for row in tl.static_range(16):
        result += tl.gather(vk, tl.full((1, 128), row, tl.int32), axis=0)
    idx = (head * parts + part).to(tl.int64)
    tl.store(values + idx * 128 + qloc, tl.reshape(result, (128,)))
    tl.store(maxima + idx, common_max)
    tl.store(rowsums + idx, tl.sum(tl.where(warp == 0, totals, 0.0), axis=0))


@triton.jit
def _vec_merge(values, maxima, rowsums, output, parts, PART_BLOCK: tl.constexpr):
    head = tl.program_id(0)
    lane = tl.arange(0, PART_BLOCK)
    channels = tl.arange(0, 128)
    head_base = head.to(tl.int64) * parts
    max_value = tl.max(
        tl.load(maxima + head_base + lane, lane < parts, float("-inf")), axis=0
    )
    numerator = tl.zeros((128,), tl.float32)
    denominator = 0.0
    for part in range(parts):
        idx = head_base + part
        scale = tl.exp(tl.load(maxima + idx) - max_value)
        numerator = tl.fma(scale, tl.load(values + idx * 128 + channels), numerator)
        denominator = tl.fma(scale, tl.load(rowsums + idx), denominator)
    tl.store(output + head * 128 + channels, numerator / denominator)


def flash_attention(query, key, value, mask, output, scale):
    """Consume graph buffers already resident on a single MLU."""
    all_tensors = (query, key, value, mask, output)
    if query.device.type != "mlu" or any(t.device != query.device for t in all_tensors):
        raise ValueError("GGML FlashAttention requires one common MLU device")
    if tuple(t.dtype for t in all_tensors) != (
        torch.float32,
        torch.bfloat16,
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        raise ValueError("expected FP32 Q, BF16 K/V, F16 mask and FP32 output")
    if any(t.ndim != 4 for t in all_tensors):
        raise ValueError("expected rank-4 GGML graph buffers")
    batch, heads, query_count, width = query.shape
    key_count = key.shape[-2]
    if (
        batch != 1
        or width != 128
        or query_count < 1
        or key_count <= 0
        or key_count % 256
        or key.shape != (1, heads, key_count, width)
        or value.shape != key.shape
        or mask.shape[:2] != (1, 1)
        or mask.shape[-1] != key_count
        or mask.shape[-2] < triton.cdiv(query_count, 64) * 64
        or output.shape != (1, query_count, heads, width)
        or not output.is_contiguous()
    ):
        raise ValueError(
            "GGML FlashAttention graph layout differs from the supported attention shape"
        )
    _launch_flash(*(t.contiguous() for t in (query, key, value, mask)), output, scale)


def _launch_flash(query, key, value, mask, output, scale):
    _, heads, query_count, width = query.shape
    key_count = key.shape[-2]
    if query_count == 1:
        parts = ampere_vec_parts(key_count, heads)
        values = output.new_empty((heads * parts, width))
        maxima = output.new_empty(heads * parts)
        rowsums = output.new_empty(heads * parts)
        _vec_partial[(parts, heads)](
            query, key, value, mask, values, maxima, rowsums, key_count, parts, scale
        )
        _vec_merge[(heads,)](
            values, maxima, rowsums, output, parts, triton.next_power_of_2(parts)
        )
        return

    qtile, ktile, intervals = ampere_segments(query_count, key_count, heads, 216)
    rows_per_program = min(qtile, 16)
    qt_count = triton.cdiv(query_count, qtile)
    schedule = []
    offsets = [0]
    for dst, spans in enumerate(intervals):
        schedule.extend((dst, start, stop) for start, stop in spans)
        offsets.append(len(schedule))
    config = torch.tensor(schedule, dtype=torch.int32, device=query.device)
    output_offsets = torch.tensor(offsets, dtype=torch.int32, device=query.device)
    caps = torch.empty(qt_count, dtype=torch.int32, device=query.device)
    scan = query_count >= 1024
    if scan:
        _scan_kv_mask[(qt_count,)](mask, caps, key_count, qtile)
    values = output.new_empty((len(schedule), qtile, width))
    maxima = output.new_empty((len(schedule), qtile))
    rowsums = output.new_empty((len(schedule), qtile))
    _mma_scheduled[(len(schedule), qtile // rows_per_program)](
        query,
        key,
        value,
        mask,
        config,
        caps,
        values,
        maxima,
        rowsums,
        query_count,
        key_count,
        qt_count,
        scale,
        qtile,
        ktile,
        rows_per_program,
        scan,
        enable_fp_fusion=False,
    )
    _mma_merge[(len(intervals), qtile // rows_per_program)](
        values,
        maxima,
        rowsums,
        output_offsets,
        output,
        qt_count,
        query_count,
        heads,
        qtile,
        rows_per_program,
    )

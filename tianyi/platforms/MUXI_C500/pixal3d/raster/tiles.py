"""Visit each 8 by 8 tile in face order, including clipped subtriangles."""

import numpy as np

from .geometry import CR_BIN_LOG2, CR_TILE_LOG2


def expand_rectangles(lox, loy, hix, hiy):
    lox = np.asarray(lox, dtype=np.int64)
    loy = np.asarray(loy, dtype=np.int64)
    hix = np.asarray(hix, dtype=np.int64)
    hiy = np.asarray(hiy, dtype=np.int64)
    widths = hix - lox + 1
    heights = hiy - loy + 1
    if np.any(widths <= 0) or np.any(heights <= 0):
        raise ValueError("rectangle bounds must be nonempty")
    counts = widths * heights
    total = int(counts.sum())
    if total == 0:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty.copy(), empty.copy()
    offsets = np.cumsum(counts, dtype=np.int64) - counts
    owner = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    local = np.arange(total, dtype=np.int64) - np.repeat(offsets, counts)
    local_width = widths[owner]
    return (
        owner,
        lox[owner] + (local % local_width),
        loy[owner] + (local // local_width),
    )


def setup_arrays(setups, viewport):
    if not setups:
        return {
            "keys": np.empty((0,), dtype=np.int64),
            "face_ids": np.empty((0,), dtype=np.int64),
            "p0x": np.empty((0,), dtype=np.int64),
            "p0y": np.empty((0,), dtype=np.int64),
            "p1x": np.empty((0,), dtype=np.int64),
            "p1y": np.empty((0,), dtype=np.int64),
            "p2x": np.empty((0,), dtype=np.int64),
            "p2y": np.empty((0,), dtype=np.int64),
            "viewport": viewport,
        }
    return {
        "keys": np.asarray([item.queue_key for item in setups], dtype=np.int64),
        "face_ids": np.asarray([item.face_id for item in setups], dtype=np.int64),
        "p0x": np.asarray([item.p0[0] for item in setups], dtype=np.int64),
        "p0y": np.asarray([item.p0[1] for item in setups], dtype=np.int64),
        "p1x": np.asarray([item.p1[0] for item in setups], dtype=np.int64),
        "p1y": np.asarray([item.p1[1] for item in setups], dtype=np.int64),
        "p2x": np.asarray([item.p2[0] for item in setups], dtype=np.int64),
        "p2y": np.asarray([item.p2[1] for item in setups], dtype=np.int64),
        "viewport": viewport,
    }


def bin_bounds(records):
    if len(records["keys"]) == 0:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty.copy(), empty.copy(), empty.copy(), 16, 16
    viewport = records["viewport"]
    subpixel_size = 16
    bin_log = CR_BIN_LOG2 + CR_TILE_LOG2 + 4
    bin_pixels = 1 << (CR_BIN_LOG2 + CR_TILE_LOG2)
    width_bins = viewport.size_x // bin_pixels
    height_bins = viewport.size_y // bin_pixels
    v0x = records["p0x"] + viewport.size_x * (subpixel_size // 2)
    v0y = records["p0y"] + viewport.size_y * (subpixel_size // 2)
    d01x = records["p1x"] - records["p0x"]
    d01y = records["p1y"] - records["p0y"]
    d02x = records["p2x"] - records["p0x"]
    d02y = records["p2y"] - records["p0y"]
    low_x = np.clip(
        (v0x + np.minimum.reduce([d01x, np.zeros_like(d01x), d02x])) >> bin_log,
        0,
        width_bins - 1,
    )
    low_y = np.clip(
        (v0y + np.minimum.reduce([d01y, np.zeros_like(d01y), d02y])) >> bin_log,
        0,
        height_bins - 1,
    )
    high_x = np.clip(
        (v0x + np.maximum.reduce([d01x, np.zeros_like(d01x), d02x])) >> bin_log,
        0,
        width_bins - 1,
    )
    high_y = np.clip(
        (v0y + np.maximum.reduce([d01y, np.zeros_like(d01y), d02y])) >> bin_log,
        0,
        height_bins - 1,
    )
    return low_x, low_y, high_x, high_y, width_bins, height_bins


def tile_bounds_for_pairs(records, owner, bin_x, bin_y):
    viewport = records["viewport"]
    tile_log = CR_TILE_LOG2 + 4
    bin_log = tile_log + CR_BIN_LOG2
    origin_x = (bin_x << bin_log) - viewport.size_x * 8
    origin_y = (bin_y << bin_log) - viewport.size_y * 8
    v0x = records["p0x"][owner] - origin_x
    v0y = records["p0y"][owner] - origin_y
    d01x = records["p1x"][owner] - records["p0x"][owner]
    d01y = records["p1y"][owner] - records["p0y"][owner]
    d02x = records["p2x"][owner] - records["p0x"][owner]
    d02y = records["p2y"][owner] - records["p0y"][owner]
    width_tiles = viewport.size_x // (1 << CR_TILE_LOG2)
    height_tiles = viewport.size_y // (1 << CR_TILE_LOG2)
    max_x = np.minimum(width_tiles - (bin_x << CR_BIN_LOG2), 1 << CR_BIN_LOG2) - 1
    max_y = np.minimum(height_tiles - (bin_y << CR_BIN_LOG2), 1 << CR_BIN_LOG2) - 1
    low_x = np.clip(
        (v0x + np.minimum.reduce([d01x, np.zeros_like(d01x), d02x])) >> tile_log,
        0,
        max_x,
    )
    low_y = np.clip(
        (v0y + np.minimum.reduce([d01y, np.zeros_like(d01y), d02y])) >> tile_log,
        0,
        max_y,
    )
    high_x = np.clip(
        (v0x + np.maximum.reduce([d01x, np.zeros_like(d01x), d02x])) >> tile_log,
        0,
        max_x,
    )
    high_y = np.clip(
        (v0y + np.maximum.reduce([d01y, np.zeros_like(d01y), d02y])) >> tile_log,
        0,
        max_y,
    )
    return low_x, low_y, high_x, high_y, width_tiles


def make_tile_entries(records):
    lox, loy, hix, hiy, width_bins, _ = bin_bounds(records)
    owner, bin_x, bin_y = expand_rectangles(lox, loy, hix, hiy)
    if len(owner) == 0:
        return {
            "owner": owner,
            "bin_index": owner.copy(),
            "tile_x": owner.copy(),
            "tile_y": owner.copy(),
            "tile_index": owner.copy(),
            "keys": owner.copy(),
        }
    tx0, ty0, tx1, ty1, width_tiles = tile_bounds_for_pairs(
        records, owner, bin_x, bin_y
    )
    tile_owner, local_tx, local_ty = expand_rectangles(tx0, ty0, tx1, ty1)
    source_owner = owner[tile_owner]
    tile_x = bin_x[tile_owner] * (1 << CR_BIN_LOG2) + local_tx
    tile_y = bin_y[tile_owner] * (1 << CR_BIN_LOG2) + local_ty
    return {
        "owner": source_owner,
        "bin_index": bin_x[tile_owner] + width_bins * bin_y[tile_owner],
        "tile_x": tile_x,
        "tile_y": tile_y,
        "tile_index": tile_x + width_tiles * tile_y,
        "keys": records["keys"][source_owner],
    }


def ordered_tiles(records):
    tiles = make_tile_entries(records)
    indices = tiles["tile_index"]
    if not len(indices):
        return
    order = np.lexsort((tiles["keys"], indices))
    cuts = np.flatnonzero(np.diff(indices[order])) + 1
    for group in np.split(order, cuts):
        first = group[0]
        yield (
            int(tiles["tile_x"][first]),
            int(tiles["tile_y"][first]),
            tiles["owner"][group].tolist(),
        )

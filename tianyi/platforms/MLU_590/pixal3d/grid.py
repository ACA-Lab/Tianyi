"""Deterministic two/three-dimensional launches below the MLU grid ceiling."""

from __future__ import annotations

import math

MAX_GRID_X = 65535
MAX_GRID_Y = 65535
MAX_GRID_Z = 65535


def split_1d(work_items: int) -> tuple[int, int]:
    """Map a logical one-dimensional program range to bounded (x, y)."""
    if work_items <= 0:
        return 0, 1
    x = min(int(work_items), MAX_GRID_X)
    y = int(math.ceil(work_items / x))
    if y > MAX_GRID_Y:
        raise ValueError(f"logical work range exceeds bounded x*y grid: {work_items}")
    return x, y


def block_grid(element_count: int, block: int) -> tuple[tuple[int, int], int]:
    if block <= 0:
        raise ValueError("block must be positive")
    blocks = (int(element_count) + block - 1) // block
    grid_x, grid_y = split_1d(blocks)
    return (grid_x, grid_y), blocks


def row_offset_grid(rows: int, offsets: int) -> tuple[int, int, int]:
    if offsets <= 0 or offsets > MAX_GRID_Z:
        raise ValueError(f"offset count exceeds bounded z grid: {offsets}")
    grid_x, grid_y = split_1d(rows)
    return grid_x, grid_y, int(offsets)

import hashlib
import struct
from pathlib import Path


def mask(index):
    value = 0
    row = (index >> 5) % 12 - 3
    swap_xy = bool(index & 2)
    negate_x = bool(index & 1)
    for column in range(4):
        x = column + (4 if index >= 384 else 0)
        for y in range(8):
            if (y < row) == (swap_xy ^ negate_x):
                continue
            a, b = (y, x) if swap_xy else (x, y)
            value |= 1 << ((7 - a if negate_x else a) + 8 * b)
        row += (index >> (4 - column)) & 1
    return value


table = struct.pack("<768Q", *map(mask, range(768)))
assert (
    hashlib.sha256(table).hexdigest()
    == "610c4fcb4631be641d3ce487ea238b33e2731f2f4bc37c35392d988f9f42dd49"
)
Path("COVER8X8_LUT.bin").write_bytes(table)

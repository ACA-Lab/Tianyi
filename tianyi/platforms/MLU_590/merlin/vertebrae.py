"""Thoracolumbar label IDs used by VerSe masks."""

VERTEBRAE = {
    **{f"T{i}": 7 + i for i in range(1, 13)},
    **{f"L{i}": 19 + i for i in range(1, 7)},
    "T13": 28,
}

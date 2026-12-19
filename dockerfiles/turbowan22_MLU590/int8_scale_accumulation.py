"""Apply INT8 block scales without expanding them to a dense matrix."""


def accumulate_dot_tiles(accumulator, dots, block_scales, block_size=128):
    rows, columns = dots.shape
    aligned_rows = rows // block_size * block_size
    aligned_columns = columns // block_size * block_size
    for row_start, row_end in ((0, aligned_rows), (aligned_rows, rows)):
        if row_start == row_end:
            continue
        for col_start, col_end in ((0, aligned_columns), (aligned_columns, columns)):
            if col_start == col_end:
                continue
            acc = accumulator[row_start:row_end, col_start:col_end]
            dot = dots[row_start:row_end, col_start:col_end]
            scales = block_scales[
                row_start // block_size : (row_end + block_size - 1) // block_size,
                col_start // block_size : (col_end + block_size - 1) // block_size,
            ]
            shape = (
                scales.size(0),
                min(block_size, row_end - row_start),
                scales.size(1),
                min(block_size, col_end - col_start),
            )
            acc.view(shape).addcmul_(dot.view(shape), scales[:, None, :, None])

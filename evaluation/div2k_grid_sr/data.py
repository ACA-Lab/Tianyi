"""The 3 × 3 grid of 128-pixel low-resolution crops in each DIV2K pair."""

from evaluation.div2k_sr.score import image_pairs


def patches():
    for image_id, low, high in image_pairs(4):
        dx, dy = low.width - 128, low.height - 128
        for row, y in enumerate((0, dy // 2, dy)):
            for col, x in enumerate((0, dx // 2, dx)):
                name = f"{image_id}_r{row}_c{col}"
                patch = low.crop((x, y, x + 128, y + 128))
                target = high.crop((4 * x, 4 * y, 4 * x + 512, 4 * y + 512))
                yield name, patch, target

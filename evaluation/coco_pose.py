"""Draw annotated COCO joints and limbs at the source image resolution."""

from PIL import Image, ImageDraw

LIMBS = [
    (15, 13),
    (13, 11),
    (16, 14),
    (14, 12),
    (11, 12),
    (5, 11),
    (6, 12),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (1, 2),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
]


def draw_pose(size, people, *, line_width=2):
    canvas = Image.new("RGB", size)
    draw = ImageDraw.Draw(canvas)
    radius = min(size) // 100
    for keypoints in people:
        joints = list(zip(keypoints[::3], keypoints[1::3], keypoints[2::3]))
        for start, end in LIMBS:
            x1, y1, v1 = joints[start]
            x2, y2, v2 = joints[end]
            if v1 > 0 and v2 > 0:
                draw.line((x1, y1, x2, y2), fill=(0, 255, 0), width=line_width)
        for x, y, visible in joints:
            if visible > 0:
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius), fill=(255, 80, 80)
                )
    return canvas

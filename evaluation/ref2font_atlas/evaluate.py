"""Render the frozen font fixtures and compare generated glyph masks."""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features
from torch.hub import download_url_to_file

SIZE = 1280
CHARSET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!?.,;:-"&'
FIXTURES = Path(__file__).with_name("fonts.json")


def fit_font(font_at_size, text, width, height):
    for size in range(1200, 0, -1):
        font = font_at_size(size)
        left, top, right, bottom = font.getbbox(text)
        if right - left <= width and bottom - top <= height:
            return font
    raise ValueError(f"Cannot fit glyph {text!r} in {width} by {height}.")


def draw_centered(draw, text, font, box):
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    x0, y0, x1, y1 = box
    x = (x0 + x1 - (right - left)) / 2 - left
    y = (y0 + y1 - (bottom - top)) / 2 - top
    draw.text((round(x), round(y)), text, fill=255, font=font)


def cell_box(index):
    row, col = divmod(index, 8)
    return (
        col * 160,
        round(row * SIZE / 9),
        (col + 1) * 160,
        round((row + 1) * SIZE / 9),
    )


def render(font, folder):
    @cache
    def font_at_size(size):
        return ImageFont.truetype(str(font), size)

    aa = Image.new("L", (SIZE, SIZE))
    draw_centered(
        ImageDraw.Draw(aa),
        "Aa",
        fit_font(font_at_size, "Aa", 1040, 760),
        (0, 0, SIZE, SIZE),
    )
    aa.save(folder / "reference_Aa.png")
    atlas = Image.new("L", (SIZE, SIZE))
    draw = ImageDraw.Draw(atlas)
    for index, glyph in enumerate(CHARSET):
        draw_centered(
            draw, glyph, fit_font(font_at_size, glyph, 136, 118), cell_box(index)
        )
    atlas.save(folder / "reference_atlas.png")


def prepare(work_dir, fixtures):
    if not features.check_feature("raqm"):
        raise RuntimeError(
            "Install libfribidi0 for the archived Shalymenov Block glyph layout"
        )
    requests = []
    for position, fixture in enumerate(fixtures):
        folder = work_dir / fixture["name"]
        folder.mkdir(parents=True, exist_ok=True)
        remote = f"https://raw.githubusercontent.com/{fixture['repository']}/{fixture['revision']}"
        font = folder / Path(fixture["font"]).name
        download_url_to_file(
            f"{remote}/{fixture['font']}", str(font), hash_prefix=fixture["font_sha256"]
        )
        download_url_to_file(
            f"{remote}/{fixture['license']}",
            str(folder / "OFL.txt"),
            hash_prefix=fixture["license_sha256"],
        )
        render(font, folder)
        requests.append(
            {
                "image": str(folder / "reference_Aa.png"),
                "seed": 42 + position,
                "output": str(folder / "generated.png"),
            }
        )
    (work_dir / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


def glyph_scores(folder):
    with Image.open(folder / "reference_atlas.png") as image:
        reference = np.asarray(image.convert("L"))
    with Image.open(folder / "generated.png") as image:
        generated = np.asarray(image.convert("L"))
    if reference.shape != (SIZE, SIZE) or generated.shape != reference.shape:
        raise ValueError(f"Expected {SIZE} by {SIZE} atlases in {folder}.")
    cells = []
    for index, glyph in enumerate(CHARSET):
        x0, y0, x1, y1 = cell_box(index)
        ref_cell = reference[y0:y1, x0:x1]
        gen_cell = generated[y0:y1, x0:x1]
        target, predicted = ref_cell >= 128, gen_cell >= 128
        union = int((target | predicted).sum())
        cells.append(
            {
                "character": glyph,
                "iou": int((target & predicted).sum()) / union if union else 1.0,
                "occupied_correctly": bool(target.any() == predicted.any()),
                "grayscale_mae": float(
                    np.abs(ref_cell.astype(np.int16) - gen_cell).mean() / 255
                ),
            }
        )
    return cells


def aggregate(cells):
    return {
        "char_cell_iou_macro": float(np.mean([row["iou"] for row in cells])),
        "glyph_occupancy_accuracy": float(
            np.mean([row["occupied_correctly"] for row in cells])
        ),
        "grayscale_mae_macro": float(np.mean([row["grayscale_mae"] for row in cells])),
    }


def score(work_dir, fixtures):
    rows = []
    for fixture in fixtures:
        name = fixture["name"]
        cells = glyph_scores(work_dir / name)
        rows.append({"name": name, **aggregate(cells), "per_character": cells})
    metrics = {
        key: float(np.mean([row[key] for row in rows]))
        for key in (
            "char_cell_iou_macro",
            "glyph_occupancy_accuracy",
            "grayscale_mae_macro",
        )
    }
    return {"aggregate": metrics, "samples": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    fixtures = json.loads(FIXTURES.read_text())
    if args.command == "prepare":
        prepare(args.work_dir, fixtures)
    else:
        result = score(args.work_dir, fixtures)
        (args.work_dir / "metrics.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
        print(json.dumps(result["aggregate"]))


if __name__ == "__main__":
    main()

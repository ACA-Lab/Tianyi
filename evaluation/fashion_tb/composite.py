"""Reconstruct the try-on workflow's stitched RGB board from its three JPEGs."""

from PIL import Image, ImageOps


def outfit_board(paths):
    pictures = []
    for path in paths:
        with Image.open(path) as image:
            pictures.append(ImageOps.exif_transpose(image).convert("RGB"))
    person, top, bottom = pictures
    bottom = bottom.resize(
        (int(top.height * (bottom.width / bottom.height)), top.height),
        Image.Resampling.LANCZOS,
    )
    garments = Image.new("RGB", (top.width + bottom.width, top.height))
    garments.paste(top, (0, 0))
    garments.paste(bottom, (top.width, 0))
    garments = garments.resize(
        (person.width, int(person.width / (garments.width / garments.height))),
        Image.Resampling.LANCZOS,
    )
    board = Image.new("RGB", (person.width, person.height + garments.height))
    board.paste(person, (0, 0))
    board.paste(garments, (0, person.height))
    return board

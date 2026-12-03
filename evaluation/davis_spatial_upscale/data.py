"""Build paired 2× spatial upscaling windows from DAVIS 2017 validation frames."""

from io import BytesIO
from zipfile import ZipFile

from PIL import Image

from evaluation.davis_video_vae.data import validation_archive

WINDOWS = (
    ("breakdance", 0),
    ("breakdance", 25),
    ("breakdance", 51),
    ("dance-twirl", 0),
    ("dance-twirl", 28),
    ("dance-twirl", 57),
    ("judo", 0),
    ("lab-coat", 0),
    ("parkour", 0),
    ("parkour", 34),
    ("parkour", 67),
    ("shooting", 0),
    ("horsejump-high", 0),
    ("horsejump-high", 17),
    ("paragliding-launch", 0),
)


def paired_frames(source, sequence, start):
    references = []
    low_resolution = []
    for index in range(start, start + 33):
        member = f"DAVIS/JPEGImages/480p/{sequence}/{index:05d}.jpg"
        with Image.open(BytesIO(source.read(member))) as image:
            left = (image.width - 832) // 2
            top = (image.height - 448) // 2
            crop = image.convert("RGB").crop((left, top, left + 832, top + 448))
        references.append(crop)
        low_resolution.append(crop.resize((416, 224), Image.Resampling.LANCZOS))
    return references, low_resolution


def windows():
    with ZipFile(validation_archive()) as source:
        for sequence, start in WINDOWS:
            yield sequence, start, *paired_frames(source, sequence, start)

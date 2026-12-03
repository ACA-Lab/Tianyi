"""Prepare clean and underexposed pairs from five DAVIS validation windows."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from evaluation.davis_video_restoration.data import ffmpeg
from evaluation.davis_video_vae.data import validation_archive

WINDOWS = (
    (1, "bike-packing", 26),
    (26, "cows", 58),
    (48, "gold-fish", 30),
    (70, "loading", 16),
    (98, "soapbox", 55),
)


def prepare_cases(output):
    cases = []
    with ZipFile(validation_archive()) as archive, TemporaryDirectory() as temp:
        for position, sequence, start in WINDOWS:
            for i in range(17):
                name = f"DAVIS/JPEGImages/480p/{sequence}/{start + i:05d}.jpg"
                (Path(temp) / f"frame{i:02d}.jpg").write_bytes(archive.read(name))
            folder = output / sequence
            folder.mkdir(parents=True, exist_ok=True)
            for name, effect in (
                ("clean", ""),
                ("dark", ",eq=brightness=-0.28:contrast=0.65:saturation=0.55"),
            ):
                ffmpeg(
                    "-threads",
                    1,
                    "-framerate",
                    24,
                    "-start_number",
                    0,
                    "-i",
                    Path(temp) / "frame%02d.jpg",
                    "-frames:v",
                    17,
                    "-vf",
                    f"scale=576:320,fps=24{effect}",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    18,
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    1,
                    "-movflags",
                    "+faststart",
                    folder / f"{name}.mp4",
                )
            cases.append(
                {
                    "position": position,
                    "sequence": sequence,
                    "seed": 42 + position,
                    "video": folder / "dark.mp4",
                    "target": folder / "clean.mp4",
                    "output": folder / "restored.mp4",
                }
            )
    return cases

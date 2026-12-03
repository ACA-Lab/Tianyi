"""Download the official REDS validation archives and prepare SwiftVR requests."""

import json
import shutil
from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

DATASET = "snah/REDS"
REVISION = "62dc25d16e6f43d2214f1b365023abda86f7a0ae"
INPUT = Path("val/val_sharp_bicubic/X4")
REFERENCE = Path("val/val_sharp")
SEQUENCES = tuple(f"{i:03d}" for i in range(30))
INPUT_FRAMES = 100
OUTPUT_FRAMES = 97


def extract_frames(output, filename, prefix, count):
    archive = hf_hub_download(DATASET, filename, repo_type="dataset", revision=REVISION)
    with ZipFile(archive) as source:
        for sequence in SEQUENCES:
            folder = output / prefix / sequence
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                name = f"{i:08d}.png"
                member = (prefix / sequence / name).as_posix()
                with source.open(member) as frame, (folder / name).open("wb") as target:
                    shutil.copyfileobj(frame, target)


def prepare(output):
    dataset = output / "dataset"
    extract_frames(dataset, "val_sharp_bicubic.zip", INPUT, INPUT_FRAMES)
    extract_frames(dataset, "val_sharp.zip", REFERENCE, OUTPUT_FRAMES)
    with (output / "requests.jsonl").open("w") as stream:
        for sequence in SEQUENCES:
            request = {
                "input_path": str(dataset / INPUT / sequence),
                "output_path": str(output / "restored" / sequence),
                "fps": 24.0,
                "png_save": True,
            }
            stream.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(Path("/outputs"))

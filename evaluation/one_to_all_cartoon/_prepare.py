"""Resolve the public author dataset and reproduce its 81-frame pose controls."""

import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

from tianyi.models.one_to_all import pose_workdir

OUTPUT = Path("/outputs")


def prepare(spec):
    dataset = hf_hub_download(**spec["dataset"])
    inputs = OUTPUT / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    with ZipFile(dataset) as archive, pose_workdir():
        import infer_preprocess as author

        author.cache_base_dir = str(OUTPUT / "controls")
        with (OUTPUT / "requests.jsonl").open("w") as requests:
            for position, case in enumerate(spec["cases"]):
                reference = inputs / Path(case["reference"]).name
                reference.write_bytes(archive.read(case["reference"]))
                driving = inputs / Path(case["driving_video"]).name
                driving.write_bytes(archive.read(case["driving_video"]))
                clip = inputs / (driving.stem + "_first81.mp4")
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-i",
                        driving,
                        "-frames:v",
                        "81",
                        "-an",
                        "-vsync",
                        "0",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-crf",
                        "0",
                        clip,
                    ],
                    check=True,
                )
                author.process_one(
                    str(reference),
                    str(clip),
                    1,
                    True,
                    "ref",
                    face_change=True,
                    head_change=False,
                    without_face=False,
                )
                (control,) = Path(author.cache_base_dir).glob(
                    f"ref_{reference.stem}_driven_{clip.stem}_align_ref_*"
                )
                requests.write(
                    json.dumps(
                        {
                            "name": f"position{position:02d}_{case['id']}",
                            "reference": str(reference),
                            "control_dir": str(control),
                            "prompt": "",
                            "seed": 42 + position,
                        }
                    )
                    + "\n"
                )


if __name__ == "__main__":
    prepare(json.loads(Path(__file__).with_name("fixtures.json").read_text()))

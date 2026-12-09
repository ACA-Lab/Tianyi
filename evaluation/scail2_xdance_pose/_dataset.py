"""Download and align the 15 X-Dance driver and pose streams."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from huggingface_hub import hf_hub_download

FRAME_COUNT = 33


def frame_count(video):
    return int(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "csv=p=0",
                video,
            ],
            text=True,
        ).strip()
    )


def extract(video, dest, frame_indices):
    dest.mkdir(parents=True, exist_ok=True)
    select = "+".join(f"eq(n\\,{index})" for index in frame_indices)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            video,
            "-vf",
            f"select='{select}',scale=512:896:flags=lanczos",
            "-vsync",
            "0",
            dest / "frame_%03d.png",
        ],
        check=True,
    )


def prepare(output):
    fixture = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    samples = fixture.pop("samples")
    requests = []
    verified = {}
    for sample in samples:
        files = {}
        for role in ("image", "driver", "pose", "prompt"):
            name = sample[role]
            if name not in verified:
                path = Path(hf_hub_download(**fixture, filename=name))
                if (
                    hashlib.sha256(path.read_bytes()).hexdigest()
                    != sample[f"{role}_sha256"]
                ):
                    raise ValueError(f"Unexpected X-Dance asset: {name}")
                verified[name] = path
            files[role] = verified[name]

        case = sample["case_id"]
        folder = output / "inputs" / case
        source_frames = frame_count(files["driver"])
        if source_frames != frame_count(files["pose"]):
            raise ValueError(f"Different driver and pose frame counts for {case}")
        indices = [
            round(i * (source_frames - 1) / (FRAME_COUNT - 1))
            for i in range(FRAME_COUNT)
        ]
        extract(files["driver"], folder / "driving", indices)
        extract(files["pose"], folder / "pose", indices)
        shutil.copyfile(files["image"], folder / "reference.png")
        shutil.copyfile(files["prompt"], folder / "prompt.txt")
        requests.append(
            {
                "sample_dir": str(folder),
                "seed": sample["seed"],
                "output": str(output / "videos" / f"{case}.mp4"),
            }
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


if __name__ == "__main__":
    prepare(Path("/outputs"))

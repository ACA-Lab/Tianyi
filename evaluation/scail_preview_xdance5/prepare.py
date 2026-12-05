"""Stage the five X-Dance inputs used in the archived evaluation."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download
from PIL import Image

from evaluation.vbench_i2v._score import DIMENSIONS

FIXTURES = Path(__file__).with_name("fixtures.json")


def main():
    spec = json.loads(FIXTURES.read_text())
    dataset = Path(
        snapshot_download(**spec["dataset"], allow_patterns=list(spec["files"]))
    )
    for name, expected in spec["files"].items():
        if hashlib.sha256((dataset / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected X-Dance asset content: {name}")

    output = Path("/outputs")
    images = output / "inputs"
    images.mkdir(exist_ok=True)
    requests = []
    annotations = []
    for case in spec["fixtures"]:
        assets = {role: dataset / path for role, path in case["assets"].items()}
        prompt = " ".join(assets["prompt_file"].read_text(encoding="utf-8").split())
        fixture_id = case["fixture_id"]
        if prompt != case["prompt"]:
            raise ValueError(f"Unexpected X-Dance prompt for {fixture_id}")

        condition = output / "conditions" / fixture_id
        condition.mkdir(parents=True, exist_ok=True)
        reference = assets["reference_image"]
        shutil.copyfile(reference, condition / "ref.jpg")
        with Image.open(reference) as image:
            image.convert("RGB").save(images / case["image_name"])
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                assets["pose_video"],
                "-frames:v",
                str(spec["frames"]),
                "-an",
                "-pix_fmt",
                "yuv444p",
                "-c:v",
                "libx264",
                "-crf",
                "0",
                "-preset",
                "ultrafast",
                condition / "rendered.mp4",
            ],
            check=True,
        )
        requests.append(
            dict(
                prompt=prompt,
                condition=str(condition),
                output=str(output / "videos" / f"{fixture_id}.mp4"),
            )
        )
        annotations.append(
            dict(
                prompt_en=prompt,
                image_name=case["image_name"],
                dimension=DIMENSIONS,
                auxiliary_info={"case_id": fixture_id},
            )
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests),
        encoding="utf-8",
    )
    (output / "annotations.json").write_text(
        json.dumps(annotations, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

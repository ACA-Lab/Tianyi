"""Generate the 11 frozen COCO face fixtures and score face-mesh agreement."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]


def prepare(output):
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    images = output / "images"
    images.mkdir(exist_ok=True)
    rows = []
    for fixture in fixtures:
        name = f"COCO_val2014_{fixture['image_id']:012d}.jpg"
        url = f"https://s3.amazonaws.com/images.cocodataset.org/val2014/{name}"
        with urlopen(url, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != fixture["image_sha256"]:
            raise ValueError(f"Unexpected content for {name}")
        (images / name).write_bytes(content)
        index = fixture["sample_index"]
        rows.append(
            {
                "sample_index": index,
                "image": f"/outputs/images/{name}",
                "prompt": fixture["caption"],
                "seed": 42 + index,
                "output": f"/outputs/generated/sample_{index:03d}.png",
            }
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/coco_face_mesh")
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/models/controlnet_mediapipe_face/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-mediapipe-face-eval",
            "python",
            "-m",
            "evaluation.coco_face_mesh.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

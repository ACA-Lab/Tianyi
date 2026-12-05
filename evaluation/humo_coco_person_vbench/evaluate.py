"""Score HuMo on 15 fixed COCO val2014 image and caption pairs."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from shutil import copyfile

from evaluation.coco_images import coco_sources

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("fixtures.json")
MODEL = ROOT / "tianyi/models/wan21_humo_17b_q4_k_s"


def prepare(output):
    fixtures = json.loads(FIXTURES.read_text())["fixtures"]
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    annotations = []
    requests = []
    for row, source in coco_sources(output, fixtures):
        copyfile(source, inputs / row["image_name"])
        annotations.append(
            {
                "prompt_en": row["prompt"],
                "image_name": row["image_name"],
                "dimension": row["dimensions"],
                "image_type": "human_person_keypoint",
            }
        )
        requests.append(
            {
                "prompt": row["prompt"],
                "seed": row["seed"],
                "image": f"/outputs/inputs/{row['image_name']}",
                "output": f"/outputs/videos/{row['fixture_id']}.mp4",
            }
        )
    (output / "annotations.json").write_text(
        json.dumps(annotations, ensure_ascii=False)
    )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/wan21_humo_17b_q4_k_s/coco-person15"),
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [MODEL / "run.sh", "--requests", "/outputs/requests.jsonl"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu117-vbench",
            "python",
            "-m",
            "evaluation.vbench_i2v._score",
            "--fixtures",
            str(FIXTURES.relative_to(ROOT)),
            "--expected-frames",
            "33",
            "--exclude-camera-motion",
            "--metric-name",
            "vbench_i2v_macro_mean_9_humo_coco_person15_proxy_excluding_camera_motion",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

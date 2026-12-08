"""Score LTX Best Face ID on MLU590 with the publisher's portrait."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    from evaluation.ltx_best_face_id_vbench.evaluate import prepare_fixture

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("ltx_best_face_id",))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ltx_best_face_id/mlu590")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        prepare_fixture(output, fixture)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/ltx_best_face_id/run.sh",
                "--image",
                "/outputs/reference.png",
                "--prompt",
                fixture["prompt"],
                "--seed",
                str(fixture["seed"]),
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--vbench-t2v",
            "-m",
            "evaluation.vbench_t2v.score_clip",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            fixture["prompt"],
            "--expected-frames",
            str(fixture["frames"]),
            "--device",
            "mlu:0",
            "--framewise-background",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()

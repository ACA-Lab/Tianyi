"""Evaluate LTX 0.9.7 pose control on 15 DAVIS windows."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "ltx097_pose_control"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[MODEL], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs") / MODEL / "davis-mlu590"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    judge = [
        ROOT / "scripts/run_mlu590.sh",
        "--ltx-pose-guides",
        "-m",
        "evaluation.davis_pose.evaluate_MLU590",
    ]
    subprocess.run([*judge, "prepare"], env=env, check=True)
    infer = ROOT / "tianyi/platforms/MLU_590" / MODEL / "run.sh"
    subprocess.run(
        [infer, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run([*judge, "score"], env=env, check=True)


def run_stage(stage):
    from evaluation.davis_pose.data import load_detector, prepare_cases
    from evaluation.davis_pose.score import score_cases

    output = Path("/outputs")
    requests = output / "requests.jsonl"
    detector = load_detector()
    if stage == "prepare":
        cases = prepare_cases(detector, output)
        requests.write_text(
            "".join(json.dumps(case, default=str) + "\n" for case in cases)
        )
    else:
        cases = [json.loads(line) for line in requests.read_text().splitlines()]
        for case in cases:
            case["keypoints"] = Path(case["keypoints"])
            case["output"] = Path(case["output"])
        score_cases(detector, cases, output)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 2 and sys.argv[1] in {"prepare", "score"}:
        run_stage(sys.argv[1])
    else:
        main()

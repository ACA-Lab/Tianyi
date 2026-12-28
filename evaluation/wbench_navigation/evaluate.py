"""Track the 15 first-turn WBench clips and compute navigation Accuracy."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from src.evaluate import evaluate_navigation

FIXTURES = Path(__file__).with_name("fixtures.json")
WBENCH = Path("/opt/tianyi/wbench")
WEIGHTS = "meituan-longcat/WBench-weights"
REVISION = "1c5fde9aed33c2659a620e244d0151b7741e237d"


def prepare_weights(directory):
    snapshot = Path(
        snapshot_download(
            WEIGHTS,
            revision=REVISION,
            allow_patterns=[
                "megasam/*.pth",
                "megasam/huggingface/hub/models--lpiccinelli--unidepth-v2-vitl14/snapshots/*/config.json",
                "megasam/huggingface/hub/models--lpiccinelli--unidepth-v2-vitl14/snapshots/*/model.safetensors",
            ],
        )
    )
    directory.mkdir(parents=True, exist_ok=True)
    link = directory / "megasam"
    link.unlink(missing_ok=True)
    link.symlink_to(snapshot / "megasam", target_is_directory=True)


def track_video(video, pose, weights):
    subprocess.run(
        [
            sys.executable,
            WBENCH / "tools/run_megasam.py",
            "--video",
            video,
            "--output",
            pose,
            "--gpus",
            "0",
            "--target_fps",
            "15",
        ],
        env={**os.environ, "WBENCH_WEIGHTS_DIR": str(weights)},
        check=True,
    )


def evaluate(output, *, track=track_video):
    fixture = json.loads(FIXTURES.read_text())
    poses = output / "poses"
    weights = output / "weights"
    prepare_weights(weights)

    rows = []
    for entry in fixture["cases"]:
        case_id = entry["case_id"]
        name = f"case_{case_id}"
        video = output / "videos" / f"{name}_combined.mp4"
        pose = poses / f"{name}_combined.npz"
        pose.unlink(missing_ok=True)
        track(video, pose, weights)
        case = json.loads((output / "cases" / f"{name}.json").read_text())
        accuracy = evaluate_navigation(str(pose), case)["accuracy"]
        if accuracy is None or not math.isfinite(accuracy):
            raise ValueError(
                f"WBench returned invalid navigation Accuracy for case {case_id}"
            )
        rows.append(
            {"case_id": case_id, "action": entry["action"], "accuracy": accuracy}
        )

    summary = {
        "metric": "WBench first-turn navigation Accuracy",
        "accuracy": sum(row["accuracy"] for row in rows) / len(rows),
        "cases": rows,
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"accuracy": summary["accuracy"], "cases": len(rows)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    evaluate(args.output.resolve())


if __name__ == "__main__":
    main()

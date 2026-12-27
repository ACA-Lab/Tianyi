"""Evaluate MediaPipe Face ControlNet on the 11 COCO portraits with Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.coco_face_mesh.evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/coco_face_mesh_ascend910b")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_ASCEND_PYTHONPATH": (
            "/opt/face-mesh:/opt/sd1:/opt/sd15:/opt/tianyi/wam"
        ),
    }
    if not args.score_only:
        output.mkdir(parents=True, exist_ok=True)
        prepare(output)
        launcher = (
            ROOT / "tianyi/platforms/Ascend_910B/controlnet_mediapipe_face/run.sh"
        )
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"], check=True, env=env
        )
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.coco_face_mesh.score",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()

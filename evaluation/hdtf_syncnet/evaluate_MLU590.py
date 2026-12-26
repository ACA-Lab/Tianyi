"""Generate the paired HDTF test clip and score its SyncNet distance."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("multitalk",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (args.output_dir or Path("outputs") / args.model / "hdtf-mlu590").resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    run = [ROOT / "scripts/run_mlu590.sh", "--multitalk", "-m"]
    subprocess.run([*run, "evaluation.hdtf_syncnet._inputs"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--image",
            "/outputs/reference.png",
            "--audio",
            "/outputs/condition.wav",
            "--prompt",
            (output / "prompt.txt").read_text(),
            "--output",
            "/outputs/video.mp4",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            *run,
            "evaluation.hdtf_syncnet._score",
            "/outputs/video.mp4",
            "/outputs/metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

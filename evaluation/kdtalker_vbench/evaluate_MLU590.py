"""Score KDTalker on MLU590 with the synthetic id0888 portrait and LibriSpeech clip."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    from evaluation.kdtalker_vbench.evaluate import PROMPT, prepare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("kdtalker",))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/kdtalker/vbench-mlu590")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        prepare(output)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/kdtalker/run.sh",
                "--portrait",
                "/outputs/portrait.png",
                "--audio",
                "/outputs/driving.wav",
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--vbench-cpu",
            "-m",
            "evaluation.vbench_t2v.score_clip",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            PROMPT,
            "--expected-frames",
            "200",
            "--device",
            "cpu",
            "--exclude-dimension",
            "human_action",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()

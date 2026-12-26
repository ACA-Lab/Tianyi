"""Run the first CoInteract demo on MLU590 and score nine VBench dimensions."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    from evaluation.cointeract_vbench.evaluate import prepare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["cointeract"])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/cointeract/vbench-mlu590")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only and (output / "000.mp4").exists():
        parser.error(
            "000.mp4 already exists. Use --score-only or choose another --output-dir."
        )
    prompt = prepare(output, score_only=args.score_only)
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/cointeract/run.sh",
                "--csv",
                "/outputs/demo.csv",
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
            "/outputs/000.mp4",
            "--prompt",
            prompt,
            "--expected-frames",
            "16",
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

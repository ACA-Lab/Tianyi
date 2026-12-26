"""Generate and score the five DAVIS directional relighting clips on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ltx23_relight"], required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/ltx23_relight/davis_relight_mlu590",
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    generate = (
        "from evaluation.davis_relight.generate import main; "
        "from tianyi.platforms.MLU_590.ltx23_relight.infer import relight_server; "
        "main(server=relight_server)"
    )
    for stage in (
        ["--ltx-video-edit", "-c", generate],
        ["--davis-relight-score", "-m", "evaluation.davis_relight.score"],
    ):
        subprocess.run(
            [ROOT / "scripts/run_mlu590.sh", *stage, "--output-dir", "/outputs"],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()

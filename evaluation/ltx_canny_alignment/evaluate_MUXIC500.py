"""Generate and score the LTX-2.3 Canny walking clip on MetaX C500."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads(Path(__file__).with_name("fixture.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ltx_canny_alignment/muxic500")
    )
    parser.add_argument("--prediction", type=Path, help="Score an existing MP4.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
    }
    cpu = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.ltx_canny_alignment._benchmark",
    ]
    subprocess.run([*cpu, "prepare", "/outputs"], env=env, check=True)
    if args.prediction is None:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/ltx23_chinese_drama_canny/run.sh",
                "--guides",
                "/outputs/guides",
                "--prompt",
                FIXTURE["prompt"],
                "--seed",
                str(FIXTURE["seed"]),
                "--output",
                "/outputs/generated.mp4",
            ],
            env=env,
            check=True,
        )
    elif args.prediction.resolve() != output / "generated.mp4":
        shutil.copyfile(args.prediction, output / "generated.mp4")
    subprocess.run([*cpu, "score", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()

"""Evaluate ObjectVGGT relative camera rotation on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("object_vggt",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or Path("outputs") / args.model / "dora5-mlu590"
    ).resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    run = [
        ROOT / "scripts/run_mlu590.sh",
        "--dora-object-eval",
        "-m",
        "evaluation.dora_object_vggt.evaluate",
    ]
    subprocess.run([*run, "prepare", "--work-dir", "/outputs"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.json",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*run, "score", "--work-dir", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()

"""Simplify the GSO reference mesh on C500 and score both surfaces on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.gso_reference_mesh import fetch_reference
from evaluation.meshanything_v2_gso.evaluate import (
    REFERENCE_SHA256,
    REFERENCE_URL,
    ROOT,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/meshanything_v2_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fetch_reference(output / "reference.obj", REFERENCE_URL, REFERENCE_SHA256)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/meshanything_v2/run.sh",
                "--input",
                "/outputs/reference.obj",
                "--output",
                "/outputs/generated.obj",
                "--seed",
                "42",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.meshanything_v2_gso.score",
        ],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/hunyuan3d2/geometry"},
        check=True,
    )


if __name__ == "__main__":
    main()

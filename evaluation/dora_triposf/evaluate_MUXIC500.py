"""Evaluate TripoSF on the five Dora Level 1 meshes using MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("triposf",), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/triposf/dora"))
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/triposf:/opt/tianyi/triposf/deps"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-c",
            "from evaluation.dora_triposf.score import main; "
            "from tianyi.platforms.MUXI_C500.triposf.infer import load_model; "
            "main(load_model)",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

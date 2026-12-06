"""Generate and score the 100 frozen RenderFormer GSO scenes on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("renderformer_v1_1_swin_large",)
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "gso-hdr-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    container = [ROOT / "scripts/run_mlu590.sh", "--renderformer"]
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [*container, "-m", "evaluation.gso_renderformer.prepare"], env=env, check=True
    )
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--renderformer-cycles",
            "-b",
            "--python-exit-code",
            "1",
            "--python",
            "/workspace/evaluation/gso_renderformer/render_references.py",
            "--",
            "/outputs",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [*container, "-m", "evaluation.gso_renderformer.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()

"""Evaluate ImageDream and its Diffusers port on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.imagedream_sdxl.evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("multi_view_diffusion", "imagedream"),
        default="multi_view_diffusion",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "imagedream_sdxl"
    ).resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
                "--requests",
                "/outputs/requests.json",
            ],
            env=env,
            check=True,
        )
    native = args.model == "imagedream"
    transformers = "transformers-4.51" if native else "transformers-4.53"
    env["TIANYI_MUXI_PYTHONPATH"] = (
        f"/opt/tianyi/{transformers}:/opt/tianyi/qwen-edit-sdpa"
    )
    command = [ROOT / "scripts/run_muxic500.sh"]
    if not native:
        command.append("--cpu")
    command.extend(["-m", "evaluation.imagedream_sdxl.score"])
    command.extend(["--composited"] if native else ["--device", "cpu"])
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()

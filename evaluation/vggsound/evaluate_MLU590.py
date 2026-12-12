"""Evaluate ThinkSound Light on 100 fixed VGGSound test clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["thinksound"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (args.output_dir or Path("outputs") / args.model) / "vggsound"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "scripts/run_mlu590.sh"
    infer = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [runner, "--thinksound-input", "-m", "evaluation.vggsound.prepare"],
        env=env,
        check=True,
    )
    for shard in range(4):
        subprocess.run(
            [
                infer,
                "--manifest",
                f"/outputs/batch-{shard}.csv",
                "--output",
                "/outputs/audio",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [runner, "--thinksound", "-m", "evaluation.vggsound.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()

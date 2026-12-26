"""Generate the HDTF MultiTalk clip on MetaX C500 and measure lip sync on CPU."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.multitalk_hdtf.evaluate import FIXTURE, MODULE, ROOT, VIDEO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("meigen_multitalk",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/multitalk_hdtf_muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "--bash", "-c"]

    if not args.score_only:
        fixture = json.loads(FIXTURE.read_text())
        subprocess.run(
            [
                *cpu,
                'export PATH="/opt/tianyi/ffmpeg44/bin:$PATH"\n'
                f"exec python3 -B -m {MODULE} --prepare-only --output-dir /outputs",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
                "--image",
                "/outputs/reference.png",
                "--audio",
                "/outputs/condition.wav",
                "--prompt",
                fixture["prompt"],
                "--seed",
                str(fixture["seed"]),
                "--output",
                f"/outputs/{VIDEO}",
            ],
            env=env,
            check=True,
        )

    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "8"
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/syncnet:/opt/tianyi/syncnet/deps:/opt/tianyi/latentsync/deps"
    )
    subprocess.run(
        [
            *cpu,
            'export PATH="/opt/tianyi/meigen-multitalk/bin:$PATH"\n'
            f"exec python3 -B -m evaluation.multitalk_hdtf.score --video /outputs/{VIDEO}",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

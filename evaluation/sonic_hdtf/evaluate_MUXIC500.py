"""Generate and score the fixed 100-clip Sonic HDTF evaluation on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.sonic_hdtf.evaluate import MODULE, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/sonic_hdtf_muxic500"
    )
    parser.add_argument("--use-prepared", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = ROOT / "scripts/run_muxic500.sh"
    if not args.score_only:
        subprocess.run(
            [
                launch,
                "--cpu",
                "-m",
                f"{MODULE}.evaluate",
                "--output-dir",
                "/outputs",
                "--prepare-only",
                *(("--use-prepared",) if args.use_prepared else ()),
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/sonic/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/sonic/score:/opt/tianyi/sonic/deps:/opt/tianyi/latentsync/deps"
    )
    subprocess.run([launch, "-m", f"{MODULE}.score", "syncnet"], env=env, check=True)


if __name__ == "__main__":
    main()

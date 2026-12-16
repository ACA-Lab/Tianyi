"""Score the first 12 future frames of 15 Open-H episodes on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.openh_future_fidelity.evaluate import FIXTURES, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/cosmos_h_surgical/openh_test15_muxic500",
    )
    spec = json.loads(FIXTURES.read_text())
    runner = ROOT / "scripts/run_muxic500.sh"
    model = ROOT / "tianyi/platforms/MUXI_C500/cosmos_h_surgical_simulator"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(parser.parse_args().output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/cosmos-h-surgical/deps",
    }
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.openh_future_fidelity.prepare"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            model / "run.sh",
            "--dataset",
            f"/outputs/dataset/{spec['procedure']}",
            "--episodes",
            ",".join(map(str, spec["episode_ids"])),
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            runner,
            "--cpu",
            "--bash",
            "-c",
            "export PATH=/opt/tianyi/ffmpeg44/bin:$PATH; "
            "exec python3 -m evaluation.openh_future_fidelity.score "
            "--comparisons /outputs/cmr_versius/comparison --output /outputs/metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

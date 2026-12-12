"""Generate and score the 15 OmniAvatar LibriSpeech clips on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.wan_s2v_syncnet.evaluate import ROOT

FIXTURES = "evaluation/omniavatar_syncnet/fixtures.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/omniavatar_14b")
    )
    output = parser.parse_args().output_dir.resolve()
    runner = ROOT / "scripts/run_muxic500.sh"
    model = ROOT / "tianyi/platforms/MUXI_C500/omniavatar_14b/run.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}

    subprocess.run(
        [
            runner,
            "--cpu",
            "-m",
            "evaluation.wan_s2v_syncnet._dataset",
            "--fixtures",
            FIXTURES,
            "--initial-noise-dir",
            "/outputs/a100-noise",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [model, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "8"
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/syncnet:/opt/tianyi/syncnet/deps:/opt/tianyi/latentsync/deps"
    )
    subprocess.run(
        [
            runner,
            "--cpu",
            "-m",
            "evaluation.wan_s2v_syncnet._score",
            "--fixtures",
            FIXTURES,
            "--muxed-audio",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

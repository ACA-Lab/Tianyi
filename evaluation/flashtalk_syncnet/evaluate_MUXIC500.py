"""Generate and score the 15 FlashTalk LibriSpeech clips on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.wan_s2v_syncnet.evaluate import ROOT

FIXTURES = "evaluation/flashtalk_syncnet/fixtures.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/soulx_flashtalk-muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    runner = ROOT / "scripts/run_muxic500.sh"
    model = ROOT / "tianyi/platforms/MUXI_C500/soulx_flashtalk/run.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}

    if not args.score_only:
        noise = output / "a100-noise"
        if not noise.is_dir():
            parser.error(f"Capture A100 noise in {noise} before running inference")
        subprocess.run(
            [
                runner,
                "--cpu",
                "-m",
                "evaluation.wan_s2v_syncnet._dataset",
                "--fixtures",
                FIXTURES,
            ],
            env=env,
            check=True,
        )
        requests = output / "requests.jsonl"
        rows = [json.loads(line) for line in requests.read_text().splitlines()]
        for row in rows:
            row["initial_noise"] = f"/outputs/a100-noise/{row['seed']}.pt"
        requests.write_text("".join(json.dumps(row) + "\n" for row in rows))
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

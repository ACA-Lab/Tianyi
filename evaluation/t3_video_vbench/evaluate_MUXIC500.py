"""Evaluate the 15 native 4K T3-Video clips on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.t3_video_vbench.evaluate import FIXTURES, METRIC, ROOT, prepare_proxy
from evaluation.vbench_t2v.evaluate import write_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("t3_video",), default="t3_video")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/t3_video/vbench-muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "scripts/run_muxic500.sh"
    fixtures = json.loads(FIXTURES.read_text())

    if not args.score_only:
        write_requests(output, {})
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/t3_video/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )

    ffmpeg = [
        runner,
        "--cpu",
        "--bash",
        "-c",
        'exec /opt/tianyi/ffmpeg44/bin/ffmpeg "$@"',
        "ffmpeg",
    ]
    prepare_proxy(output, fixtures, env, ffmpeg)
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    subprocess.run(
        [
            runner,
            "-m",
            "evaluation.vbench_t2v._score_MUXIC500",
            "--expected-frames",
            "81",
            "--framewise-background",
            "--dynamic-degree-dir",
            "/outputs/dynamic_degree",
            "--metric-name",
            METRIC,
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

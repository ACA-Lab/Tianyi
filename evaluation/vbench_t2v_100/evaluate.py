"""Generate and score the 100 frozen Zeroscope XL clips."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = Path(__file__).with_name("prompts.json")


def write_requests(output):
    output.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(PROMPTS.read_text())
    with (output / "requests.jsonl").open("w") as requests:
        for index, prompt in enumerate(prompts):
            row = {
                "prompt": prompt,
                "seed": 42 + index,
                "output": f"/outputs/videos/shard{index // 50}/{index:04d}.mp4",
            }
            requests.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/zeroscope_v2_xl/vbench"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    write_requests(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/models/zeroscope_v2_xl/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu117-vbench-custom100",
            "python",
            "-m",
            "evaluation.vbench_t2v_100.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

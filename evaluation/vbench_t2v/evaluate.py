"""Generate the 15 frozen text-to-video clips and score all 16 VBench dimensions."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Directory under tianyi/models")
    parser.add_argument(
        "--output-dir", type=Path, help="Parent directory for the evaluation"
    )
    args = parser.parse_args()
    dest = (
        (args.output_dir or Path("outputs") / args.model) / "vbench-t2v15"
    ).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    with (dest / "requests.jsonl").open("w") as file:
        for row in fixtures:
            req = {
                "prompt": row["prompt"],
                "seed": row["seed"],
                "output": f"/outputs/videos/{row['fixture_id']}.mp4",
            }
            file.write(json.dumps(req) + "\n")
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(dest)}
    subprocess.run(
        [
            ROOT / "tianyi/models" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    options = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    cmd = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu117-vbench",
        "python",
        "-m",
        "evaluation.vbench_t2v._score",
    ]
    if options.get("vbench_background_frame_batch") == 1:
        cmd.append("--framewise-background")
    subprocess.run(
        cmd, env={**env, "GPU_ID": env.get("GPU_ID", "0").split(",")[0]}, check=True
    )


if __name__ == "__main__":
    main()

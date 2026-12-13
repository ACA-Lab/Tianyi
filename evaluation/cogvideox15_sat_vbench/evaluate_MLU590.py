"""Evaluate the first 16 frames of native CogVideoX SAT I2V outputs on VBench."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("cogvideox15_5b_sat",))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/cogvideox15_5b_sat/vbench-i2v15-mlu590"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    run = ROOT / "scripts/run_mlu590.sh"
    judge = [run, "--vbench", "-m"]
    subprocess.run([*judge, "evaluation.vbench_i2v._dataset"], env=env, check=True)
    requests = args.output_dir / "requests.jsonl"
    rows = [json.loads(line) for line in requests.read_text().splitlines()]
    for row in rows:
        row["output"] = str(Path("/outputs/native_videos") / Path(row["output"]).name)
    requests.write_text("".join(json.dumps(row) + "\n" for row in rows))
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            run,
            "--cogvideo-sat",
            "-m",
            "evaluation.cogvideox15_sat_vbench._clip_MLU590",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            *judge,
            "evaluation.vbench_i2v._score_MLU590",
            "--expected-frames",
            "16",
            "--metric-name",
            "vbench_i2v_macro_mean_10_sat_first16_proxy",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

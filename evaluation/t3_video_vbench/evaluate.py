"""Evaluate 15 native 4K T3-Video clips with the archived VBench proxy."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "evaluation/vbench_t2v/fixtures.json"
RUN_A100 = ROOT / "scripts/run_a100.sh"
METRIC = "vbench_macro_mean_16_proxy_81f_dyn960"


def prepare_proxy(output, fixtures, env, ffmpeg):
    (output / "dynamic_degree").mkdir(exist_ok=True)
    for row in fixtures:
        name = row["fixture_id"] + ".mp4"
        subprocess.run(
            [
                *ffmpeg,
                "-v",
                "error",
                "-y",
                "-i",
                f"/outputs/videos/{name}",
                "-vf",
                "scale=960:544:flags=lanczos",
                "-vsync",
                "0",
                "-frames:v",
                "81",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                f"/outputs/dynamic_degree/{name}",
            ],
            env=env,
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/t3_video/vbench")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    env["GPU_ID"] = env.get("GPU_ID", "0").split(",")[0]
    fixtures = json.loads(FIXTURES.read_text())
    if not args.score_only:
        with (output / "requests.jsonl").open("w") as file:
            for row in fixtures:
                request = {
                    "prompt": row["prompt"],
                    "seed": row["seed"],
                    "output": f"/outputs/videos/{row['fixture_id']}.mp4",
                }
                file.write(json.dumps(request) + "\n")
        subprocess.run(
            [
                ROOT / "tianyi/models/t3_video/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )

    prepare_proxy(
        output, fixtures, env, [RUN_A100, "a100-cu124-py310-ffmpeg44-cpu", "ffmpeg"]
    )
    subprocess.run(
        [
            RUN_A100,
            "a100-cu117-vbench",
            "python",
            "-m",
            "evaluation.vbench_t2v._score",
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

"""Generate and score the 15 frozen VBench T2V prompts on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=("hunyuan_video15_lightx2v_distill", "longcat_video"),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (args.output_dir or Path("outputs") / args.model) / "vbench-t2v15-mlu590"
    output.mkdir(parents=True, exist_ok=True)
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    with (output / "requests.jsonl").open("w") as file:
        for row in fixtures:
            request = {
                "prompt": row["prompt"],
                "seed": row["seed"],
                "output": f"/outputs/videos/{row['fixture_id']}.mp4",
            }
            file.write(json.dumps(request) + "\n")

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    model = ROOT / "tianyi/platforms/MLU_590" / args.model
    subprocess.run(
        [model / "run.sh", "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    config = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    clip_only = args.model == "longcat_video"
    score = [
        ROOT / "scripts/run_mlu590.sh",
        "--vbench-t2v-clip" if clip_only else "--vbench-t2v",
        "-m",
        "evaluation.vbench_t2v._score_MLU590",
        "--expected-frames",
        str(config["vbench_decoded_frames"]),
        "--metric-name",
        config.get("vbench_metric", "vbench_macro_mean_16"),
        "--framewise-background",
    ]
    if clip_only:
        score.append("--clip-on-mlu")
    subprocess.run(score, env=env, check=True)


if __name__ == "__main__":
    main()

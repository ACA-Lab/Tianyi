"""Generate 15 image-conditioned videos and score the ten VBench I2V dimensions."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Model directory under tianyi/models"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Parent directory for the evaluation"
    )
    parser.add_argument("--expected-frames", type=int)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--generate-only", action="store_true")
    stage.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    model = ROOT / "tianyi/models" / args.model
    config = json.loads((model / "config.json").read_text())
    output = (args.output_dir or Path("outputs") / args.model) / "vbench-i2v15"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    judge_env = {**env, "GPU_ID": (env.get("GPU_ID") or "0").split(",")[0]}
    launcher = ROOT / "scripts/run_a100.sh"
    if not args.score_only:
        subprocess.run(
            [
                launcher,
                "a100-cu117-vbench-cpu",
                "python",
                "-m",
                "evaluation.vbench_i2v._dataset",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                model / "run.sh",
                "--requests",
                "/outputs/requests.jsonl",
                *config.get("vbench_i2v_inference_args", []),
            ],
            env=env,
            check=True,
        )
    if args.generate_only:
        return
    score_device = config.get("vbench_i2v_score_device", "cuda")
    gpu_background = config.get("vbench_i2v_gpu_background", False)
    score = [
        launcher,
        "a100-cu117-vbench-cpu"
        if score_device == "cpu" and not gpu_background
        else "a100-cu117-vbench",
        "python",
        "-m",
        "evaluation.vbench_i2v._score",
        "--device",
        score_device,
    ]
    expected_frames = args.expected_frames
    if expected_frames is None:
        expected_frames = config.get("vbench_i2v_expected_frames")
    if expected_frames is not None:
        score.extend(["--expected-frames", str(expected_frames)])
    if "vbench_i2v_metric" in config:
        score.extend(["--metric-name", config["vbench_i2v_metric"]])
    if gpu_background:
        score.append("--gpu-background")
    if config.get("vbench_i2v_disable_tf32", False):
        score.append("--disable-tf32")
    if config.get("vbench_i2v_exclude_camera_motion", False):
        score.append("--exclude-camera-motion")
    if refusal := config.get("vbench_i2v_guardrail_refusal"):
        score.extend(["--guardrail-refusal", refusal])
    subprocess.run(score, env=judge_env, check=True)


if __name__ == "__main__":
    main()

"""Run the public dance-pose example and score its 49 frames on VBench."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
MODEL = "wan21_fun_control_14b_q4_k_m"
POSE = "https://pai-aigc-photog.oss-cn-hangzhou.aliyuncs.com/cogvideox_fun/asset/v1.1/pose.mp4"
SHA256 = "fd599fffaa9a98e78b0923bc5fe6287d7024096cfcf4ddf233b4a6efc8da45a2"
PROMPT = "A person dances on a stage, full-body view."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(MODEL,), default=MODEL)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or Path("outputs") / args.model) / "vbench-mlu590"
    output.mkdir(parents=True, exist_ok=True)
    pose = output / "pose.mp4"
    if pose.exists():
        data = pose.read_bytes()
    else:
        with urlopen(POSE, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected Wan Fun pose video")
    if not pose.exists():
        pose.write_bytes(data)

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    video = "/outputs/generated.webp"
    subprocess.run(
        [
            runner,
            "--control",
            "/outputs/pose.mp4",
            "--seed",
            "370",
            "--prompt",
            PROMPT,
            "--output",
            video,
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--vbench-cpu",
            "-m",
            "evaluation.wan21_fun_control_vbench._score_MLU590",
            "--video",
            video,
            "--prompt",
            PROMPT,
            "--output",
            "/outputs/vbench_metrics.json",
            "--ffmpeg",
            "/opt/tianyi/ffmpeg44/bin/ffmpeg",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()

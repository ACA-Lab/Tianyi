"""Evaluate the Bernini-R-S2V author demo on nine VBench quality dimensions."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "tianyi/models/bernini_r_s2v"
A100 = ROOT / "scripts/run_a100.sh"


def main(
    *,
    prepare_command=(
        A100,
        "a100-cu124-py310-cpu",
        "python",
        "-m",
        "evaluation.bernini_s2v_vbench._prepare",
    ),
    generate_command=(MODEL / "run.sh",),
    score_command=(
        A100,
        "a100-cu117-vbench",
        "python",
        "-m",
        "evaluation.vbench_t2v.score_clip",
    ),
    output_name="vbench",
    model=None,
):
    parser = argparse.ArgumentParser(description=__doc__)
    if model:
        parser.add_argument("--model", choices=[model], default=model)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/bernini_r_s2v") / output_name
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    graph = json.loads((MODEL / "workflow.json").read_text())
    prompt = graph["7"]["inputs"]["text"]
    if not args.score_only:
        subprocess.run(
            prepare_command,
            env=env,
            check=True,
        )
        subprocess.run(
            [
                *generate_command,
                "--image",
                "/outputs/source.jpg",
                "--mask",
                "/outputs/speaker_mask.png",
                "--audio",
                "/outputs/speech.wav",
                "--output",
                "/outputs/bernini.mp4",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            *score_command,
            "--video",
            "/outputs/bernini.mp4",
            "--prompt",
            prompt,
            "--expected-frames",
            str(graph["14"]["inputs"]["length"]),
            "--exclude-dimension",
            "human_action",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

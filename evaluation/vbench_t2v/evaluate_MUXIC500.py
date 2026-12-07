"""Evaluate MetaX C500 video generation on the frozen VBench T2V prompts."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.vbench_t2v.evaluate import ROOT, write_requests

FRAMES = {
    "cinescale_1_3b": 17,
    "cogvideox_disney_3000": 49,
    "modelscope_damo_t2v_native": 16,
    "wan21_native_t2v_1_3b": 81,
    "wan21_t2v_1_3b": 81,
    "zeroscope_v2_576w": 24,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=FRAMES)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "vbench-t2v15-muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    cpu_score = args.model in {
        "cinescale_1_3b",
        "cogvideox_disney_3000",
        "wan21_native_t2v_1_3b",
    }
    wan = args.model == "wan21_t2v_1_3b"
    cinescale = args.model == "cinescale_1_3b"
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        prompts = None
        if wan:
            prompts = json.loads(
                Path(__file__).with_name("wan21_expanded_prompts.json").read_text()
            )
        write_requests(output, {}, prompts=prompts)
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )

    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            *(["--cpu"] if cpu_score else []),
            "-m",
            "evaluation.vbench_t2v._score_MUXIC500",
            "--expected-frames",
            str(FRAMES[args.model]),
            *(["--device", "cpu"] if cpu_score else []),
            *(["--framewise-background"] if wan or cinescale else []),
            *(
                ["--metric-name", "vbench_macro_mean_16_proxy_17f_1of5"]
                if cinescale
                else []
            ),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

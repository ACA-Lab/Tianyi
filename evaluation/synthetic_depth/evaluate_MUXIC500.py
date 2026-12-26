"""Evaluate SDXL depth conditioning on the 15 synthetic scenes on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTROLNET = "sdxl_zoe_depth_controlnet"
ADAPTER = "t2i_adapter_zoe_sdxl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(CONTROLNET, ADAPTER), default=CONTROLNET)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "synthetic_depth15"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    launcher = ROOT / "scripts/run_muxic500.sh"
    inference = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    if args.model == CONTROLNET:
        prepare = "evaluation.synthetic_depth.prepare_zoe"
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/zoedepth/zoe:/opt/tianyi/zoedepth/deps"
        )
        score_options = ["--zoe"]
    else:
        prepare = "evaluation.synthetic_depth.prepare"
        score_options = []
    subprocess.run([launcher, "-m", prepare], env=env, check=True)
    subprocess.run(
        [inference, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [launcher, "-m", "evaluation.synthetic_depth.score", *score_options],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
        },
        check=True,
    )


if __name__ == "__main__":
    main()

"""Evaluate 4× RGB portrait super-resolution on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHONPATHS = {
    "stablesr_turbo": "/opt/tianyi/stablesr-turbo/deps:/opt/tianyi/zero123",
    "aura_sr_v2": "/opt/tianyi/aura-sr",
    "deepfloyd_if_ii_l_v1": "/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57",
    "deepfloyd_if_ii_m_v1": "/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=PYTHONPATHS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "portrait-sr-muxic500"
    env = os.environ.copy()
    if args.model == "stablesr_turbo":
        env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
        scorer = ["evaluation.portrait_sr._stablesr_MUXIC500"]
    else:
        scorer = ["evaluation.portrait_sr.score", "--model", args.model]
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            *scorer,
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env={
            **env,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": PYTHONPATHS[args.model],
        },
    )


if __name__ == "__main__":
    main()

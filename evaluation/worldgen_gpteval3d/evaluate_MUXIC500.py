"""Generate and score the frozen WorldGen panorama on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.gpteval3d.evaluate import ROOT, load_prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("worldgen_panorama",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/worldgen_panorama")
    )
    args = parser.parse_args()
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    prompt = load_prompts()[protocol["prompt_index"]]
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
            "--prompt",
            prompt,
            "--seed",
            str(protocol["seed"]),
            "--output",
            "/outputs/generated.png",
        ],
        check=True,
        env=env,
    )
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/transformers-4.53"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.worldgen_gpteval3d.evaluate",
            "--score-only",
            "--device",
            "cpu",
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()

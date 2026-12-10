"""Generate and score the archived WorldGen preview on MLU590."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.gpteval3d.evaluate import PROMPTS, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["worldgen"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (args.output_dir or ROOT / "outputs/worldgen/gpteval3d").resolve()
    output.mkdir(parents=True, exist_ok=True)
    with urlopen(PROMPTS, timeout=60) as response:
        prompt = json.load(response)[70] + ", WorldGen"
    request = {"prompt": prompt, "seed": 44, "output": "/outputs/preview.png"}
    (output / "requests.jsonl").write_text(json.dumps(request) + "\n")

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--worldgen",
            "-m",
            "evaluation.gpteval3d._score_worldgen",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

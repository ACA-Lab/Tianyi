"""Evaluate GPT-Eval3D prompts on MLU590."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.gpteval3d.evaluate import PROMPTS, ROOT, requests


def worldgen_requests():
    with urlopen(PROMPTS, timeout=60) as response:
        prompt = json.load(response)[70] + ", WorldGen"
    return [{"prompt": prompt, "seed": 44, "output": "/outputs/preview.png"}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=["shap_e", "threedtopia", "worldgen"]
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (args.output_dir or ROOT / "outputs" / args.model / "gpteval3d").resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.model == "threedtopia":
        rows, profile = requests(seed=0), "--3dtopia"
    elif args.model == "shap_e":
        rows, profile = requests(), "--shap-e"
    else:
        rows, profile = worldgen_requests(), "--worldgen"
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            profile,
            "-m",
            f"evaluation.gpteval3d._score_{args.model}",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

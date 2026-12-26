"""Generate and score Shap-E views for the fixed 25 GPT-Eval3D prompts."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = "https://raw.githubusercontent.com/3DTopia/GPTEval3D/0bd0630464be1779008d85310b810d677a4d598f/data/tournament-v0/prompts.json"


def load_prompts():
    with urlopen(PROMPTS, timeout=60) as response:
        return json.load(response)


def requests(seed=1457):
    prompts = load_prompts()
    indices = Path(__file__).with_name("prompt_indices.txt").read_text().splitlines()
    return [
        {
            "prompt": prompts[int(index)],
            "seed": seed,
            "output": f"/outputs/gpteval3d_tournament_v0_{int(index):03d}",
        }
        for index in indices
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/shap_e/gpteval3d"
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests())
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            "bash",
            ROOT / "tianyi/models/shap_e/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-openai-clip",
            "python",
            "-m",
            "evaluation.gpteval3d.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

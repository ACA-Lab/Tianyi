"""Generate and score 3DTopia's native views on 25 GPT-Eval3D prompts."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.gpteval3d.evaluate import load_prompts

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/three_d_topia/gpteval3d"
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts()
    indices = Path(__file__).with_name("prompt_indices.txt").read_text().splitlines()
    requests = [
        {
            "prompt": prompts[int(index)],
            "seed": 0,
            "output": f"/outputs/gpteval3d_tournament_v0_{int(index):03d}",
        }
        for index in indices
    ]
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(request, ensure_ascii=False) + "\n" for request in requests)
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            "bash",
            ROOT / "tianyi/models/three_d_topia/run.sh",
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
            "evaluation.gpteval3d_3dtopia.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

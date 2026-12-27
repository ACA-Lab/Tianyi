"""Generate and score the LTX 2.3 Ingredients author example."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "ingredients": "ltx23_ingredients",
    "multishot": "ltx23_ingredients_multishot",
}


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=MODELS, default="ingredients")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    model = MODELS[args.variant]
    output = (args.output_dir or ROOT / "outputs" / model / "author").resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if ascend:
        env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/cpu26:/opt/comfy-qwen:/opt/sd15"
        models = ROOT / "tianyi/platforms/Ascend_910B"
        evaluator = [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.ltx_ingredients.benchmark_ascend910b",
        ]
    else:
        models = ROOT / "tianyi/models"
        evaluator = [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.ltx_ingredients.benchmark",
        ]
    evaluator.extend(["--variant", args.variant])
    subprocess.run([*evaluator, "prepare"], env=env, check=True)
    subprocess.run(
        [
            models / model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*evaluator, "score"], env=env, check=True)


if __name__ == "__main__":
    main()

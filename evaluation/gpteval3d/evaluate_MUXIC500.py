"""Generate and score the fixed Shap-E GPT-Eval3D prompts on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.gpteval3d.evaluate import ROOT, requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("shap_e",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/shap_e/gpteval3d"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests())
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        check=True,
        env=env,
    )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/hairfastgan/openai-clip:/opt/tianyi/hairfastgan/deps"
    )
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "-m", "evaluation.gpteval3d.score"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()

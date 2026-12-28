"""Score Shap-E on the 25 GPT-Eval3D prompts using one Ascend 910B."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.gpteval3d.evaluate import ROOT, requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("shap_e",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "gpteval3d-ascend910b"
    output.mkdir(parents=True, exist_ok=True)
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests())
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    env["TIANYI_ASCEND_PYTHONPATH"] = (
        "/opt/tianyi/sd-image-conditioned:/opt/pixart:/opt/klein"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            "from evaluation.gpteval3d.score import main; "
            "from tianyi.platforms.Ascend_910B.shap_e.infer import configure; "
            "configure(); main(device='npu:0')",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

"""Run the Wan UMT5 STS-B 32-pair evaluation on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate(work_dir):
    import numpy as np

    from evaluation.glue_stsb32.evaluate import prepare, score
    from tianyi.models.wan_umt5_q4_k_m.infer import embed
    from tianyi.platforms.MLU_590.wan_umt5_q4_k_m.infer import load_encoder

    prepare(work_dir)
    texts = json.loads((work_dir / "requests.json").read_text())
    np.save(work_dir / "embeddings.npy", embed(texts, load_encoder()))
    score(work_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["wan_umt5_q4_k_m"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "glue-stsb32-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--wan-umt5",
            "-c",
            "from pathlib import Path; "
            "from evaluation.glue_stsb32.evaluate_MLU590 import evaluate; "
            "evaluate(Path('/outputs'))",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()

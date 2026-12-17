"""Generate AiM samples on C500 and compare them with A100 ImageNetV2 features."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.imagenetv2_kid.evaluate import ROOT


def score():
    import numpy as np
    import torch
    from cleanfid import fid

    from evaluation.clean_fid.metrics import prepare_inception

    output = Path("/outputs")
    reference = np.load("/assets/reference_inception_features.npy")
    prepare_inception()
    device = torch.device("cpu")
    model = fid.build_feature_extractor("clean", device, use_dataparallel=False)
    generated = fid.get_folder_features(
        str(output / "generated"),
        model=model,
        device=device,
        mode="clean",
        num_workers=0,
        batch_size=32,
    )
    if reference.shape != (10000, 2048) or generated.shape != (100, 2048):
        raise ValueError("Expected 10,000 ImageNetV2 images and 100 AiM samples")
    np.random.seed(0)
    kid = fid.kernel_distance(
        reference, generated, num_subsets=100, max_subset_size=1000
    )
    np.save(output / "generated_inception_features.npy", generated)
    result = {
        "kid": float(kid),
        "generated": len(generated),
        "reference": len(reference),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=["aim_base", "aim_large", "aim_xlarge"]
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "imagenetv2_kid_muxic500"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
                "--seed",
                "42",
                "--count",
                "100",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/clean-fid:/opt/tianyi/wam"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-c",
            "from evaluation.imagenetv2_kid.evaluate_MUXIC500 import score; score()",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

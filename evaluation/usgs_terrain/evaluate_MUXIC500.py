"""Compare Terra-4M heightmaps on C500 with the USGS 3DEP references."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.usgs_terrain.evaluate import ROOT


def score():
    import torch
    from cleanfid import fid

    from evaluation.clean_fid.metrics import prepare_inception
    from evaluation.usgs_terrain.references import prepare_references
    from evaluation.usgs_terrain.score import metrics

    output = Path("/outputs")
    prepare_references(output / "references")
    prepare_inception()
    device = torch.device("cpu")
    model = fid.build_feature_extractor("clean", device, use_dataparallel=False)

    def features(paths):
        return fid.get_files_features(
            [str(path) for path in paths],
            model=model,
            batch_size=8,
            num_workers=2,
            device=device,
            mode="clean",
        )

    reference = features(
        output / "references" / f"reference_{i:03d}.png" for i in range(100)
    )
    generated = features(
        output / "generated" / f"generated_{i:03d}_seed{42 + i}.png" for i in range(100)
    )
    result = metrics(reference, generated)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["kid"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/terra_4m/usgs_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/terra_4m/run.sh",
                "--count",
                "100",
                "--seed",
                "42",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/usgs-terrain:/opt/tianyi/wam"
    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "12"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-c",
            "from evaluation.usgs_terrain.evaluate_MUXIC500 import score; score()",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

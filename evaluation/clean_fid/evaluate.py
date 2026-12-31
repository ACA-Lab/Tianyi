"""Generate 100 images and evaluate their Clean-FID reference distribution."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Directory under tianyi/models")
    parser.add_argument("--output-dir", type=Path)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--generate-only", action="store_true")
    phase.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    model = Path("tianyi/models") / args.model
    config = model / "config.json"
    scheme = json.loads((ROOT / config).read_text())["evaluation"]
    profile = scheme["profile"]
    protocol = scheme.get(
        "benchmark", "clean_fid" if "reference" in scheme else "butterfly"
    )
    run = f"{protocol}-ascend910b" if ascend else protocol
    output = (args.output_dir or Path("outputs") / args.model / run).resolve()
    if ascend:
        model = Path("tianyi/platforms/Ascend_910B") / args.model
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / model / "run.sh",
                "--seed",
                "42",
                "--count",
                str(scheme.get("generated_count", 100)),
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    if args.generate_only:
        return
    score = ["-m", f"evaluation.{protocol}._score", config]
    if ascend and protocol == "nuosu_sil":
        score.extend(["--workers", "0"])
    if ascend and protocol in (
        "clean_fid",
        "celeba_kid",
        "cifar10_kid",
        "wikiart_style",
    ):
        npu_features = args.model in {
            "cfm_cifar10_32",
            "ddpm_cifar10_demo",
            "ddpo_aesthetic_celebahq",
            "google_ddpm_bedroom",
            "google_ddpm_celebahq",
            "google_ddpm_cifar10",
            "google_ddpm_ema_bedroom",
            "google_ddpm_ema_celebahq",
            "pixel_art_jrpg_background",
            "shoe_generator",
        }
        device = "npu" if npu_features else "cpu"
        score.extend(["--device", device])
        if args.model == "ncsnpp_bedroom":
            score.extend(["--threads", "8"])
        elif args.model == "ctm_lsun_bedroom":
            score.extend(["--threads", "4"])
            env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/sd15"
    python = "/opt/vbench/bin/python" if profile == "a100-cu117-eval" else "python3"
    if ascend:
        if protocol == "wikiart_style":
            env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/fid"
        elif profile == "a100-cu124-imdb2-score":
            env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/tianyi/imdb2/deps"
        elif profile == "a100-cu124-parquet19":
            env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/parquet19"
        command = ["bash", ROOT / "scripts/run_ascend910b.sh"]
    else:
        command = [
            ROOT / "scripts/run_a100.sh",
            profile,
            "env",
            *([] if scheme.get("device") == "cuda" else ["CUDA_VISIBLE_DEVICES="]),
            "OMP_NUM_THREADS=4",
            "OPENBLAS_NUM_THREADS=4",
            python,
        ]
    subprocess.run(
        [*command, *score],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

"""Evaluate OmniDreams on the same 15 rendered CMHT windows as A100."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.cmht_omnidreams.evaluate import ROOT
from evaluation.vbench_i2v._judge_assets import prepare_judges
from evaluation.vbench_i2v._score import decode_all_frames


def prepare_requests(data, output):
    # The A100 renderer writes paths relative to the container's output mount.
    rows = (data / "requests.jsonl").read_text().splitlines()
    if len(rows) != 15:
        raise ValueError(f"Expected 15 CMHT windows, found {len(rows)}")
    with (output / "requests.jsonl").open("w") as stream:
        for line in rows:
            row = json.loads(line)
            for field in ("image", "condition"):
                relative = Path(row[field]).relative_to("/outputs")
                row[field] = str(Path("/assets") / relative)
            stream.write(json.dumps(row) + "\n")


def score(output):
    import torch

    rows = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    pairs = [(row["image"], row["output"]) for row in rows]
    for _, video in pairs:
        if decode_all_frames(video) != 29:
            raise ValueError(f"Expected 29 decoded frames in {video}")

    torch.set_num_threads(8)
    torch.manual_seed(0)
    work = output / "judges"
    with prepare_judges(work):
        from dreamsim import dreamsim
        from vbench2_beta_i2v.i2v_background import i2v_background
        from vbench2_beta_i2v.i2v_subject import i2v_subject

        dino = torch.hub.load("/opt/dino", "dino_vitb16", source="local").eval()
        dino.requires_grad_(False)
        subject, subject_rows = i2v_subject(dino, pairs, "cpu")
        del dino
        dream, _ = dreamsim(
            pretrained=True, device="cpu", cache_dir=str(work / "models")
        )
        background, background_rows = i2v_background(dream, pairs, "cpu")

    per_sample = [
        {
            "seed": request["seed"],
            "video": request["output"],
            "i2v_subject": float(subject_row["video_results"]),
            "i2v_background": float(background_row["video_results"]),
        }
        for request, subject_row, background_row in zip(
            rows, subject_rows, background_rows, strict=True
        )
    ]
    metrics = {
        "vbench_i2v_subject_proxy": float(subject),
        "vbench_i2v_background_proxy": float(background),
        "per_sample": per_sample,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("outputs/omnidreams/cmht15")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/omnidreams/cmht15-c500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if args.score_only:
        score(Path("/outputs"))
        return

    data = args.data_dir.resolve()
    output = args.output_dir.resolve()
    if output == data:
        parser.error(
            "Use a separate output directory to preserve the A100 inputs and videos."
        )
    output.mkdir(parents=True, exist_ok=True)
    prepare_requests(data, output)
    env = {
        **os.environ,
        "TIANYI_ASSET_DIR": str(data),
        "TIANYI_OUTPUT_DIR": str(output),
    }
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/omnidreams/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.cmht_omnidreams.evaluate_MUXIC500",
            "--score-only",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

"""Score DINO subject consistency over the six ReactiveGWM SF3 clips."""

import argparse
import json
import math
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from vbench2_beta_i2v.i2v_subject import i2v_subject

from evaluation.vbench_i2v._judge_assets import REPO, REVISION
from evaluation.vbench_i2v._score import decode_all_frames

CONFIG = (
    Path(__file__).resolve().parents[2] / "tianyi/models/reactivegwm_sf3/config.json"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text())
    reference = args.output_dir / "reference.png"
    torch.set_num_threads(8)
    weights = hf_hub_download(
        REPO, "dino_model/dino_vitbase16_pretrain.pth", revision=REVISION
    )
    dino = torch.hub.load("/opt/dino", "dino_vitb16", source="local", pretrained=False)
    dino.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
    dino.eval().to(args.device).requires_grad_(False)

    scores = {}
    with torch.no_grad():
        for position, case in enumerate(config["cases"]):
            video = args.output_dir / f"{position:02d}.mp4"
            if decode_all_frames(video) != config["sampling"]["num_frames"]:
                raise ValueError(f"Unexpected decoded frame count for {video}")
            score, _ = i2v_subject(dino, [(str(reference), str(video))], args.device)
            scores[case] = float(score)
            if not math.isfinite(scores[case]):
                raise ValueError(f"Non-finite i2v_subject score for {case}")

    result = {
        "i2v_subject": sum(scores.values()) / len(scores),
        "samples": scores,
    }
    (args.output_dir / "vbench_i2v_metrics.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()

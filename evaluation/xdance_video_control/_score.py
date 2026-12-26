"""Score the 15 original pairs with the VBench-I2V DINO subject metric."""

import json
import math
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from vbench2_beta_i2v.i2v_subject import i2v_subject

from evaluation.vbench_i2v._judge_assets import REPO, REVISION
from evaluation.vbench_i2v._score import decode_all_frames

METRIC = "vbench_i2v_subject_dino_15_video_control_proxy"


def score(output, *, expected_frames=None, device="cuda", check_video=None):
    torch.set_num_threads(8)
    weight = hf_hub_download(
        REPO, "dino_model/dino_vitbase16_pretrain.pth", revision=REVISION
    )
    model = torch.hub.load("/opt/dino", "dino_vitb16", source="local", pretrained=False)
    model.load_state_dict(torch.load(weight, map_location="cpu"), strict=True)
    model.to(device).eval().requires_grad_(False)
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    scores = []
    for i, request in enumerate(requests):
        if (
            expected_frames is not None
            and decode_all_frames(request["output"]) != expected_frames
        ):
            raise ValueError(f"Unexpected decoded frame count for X-Dance clip {i}")
        if check_video is not None:
            check_video(request["output"])
        value, _ = i2v_subject(model, [(request["image"], request["output"])], device)
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite subject score for X-Dance clip {i}")
        scores.append(
            {
                "position": i,
                "seed": request["seed"],
                "video": request["output"],
                "i2v_subject": value,
            }
        )
    if len(scores) != 15:
        raise ValueError(
            f"The X-Dance subject protocol requires 15 clips, got {len(scores)}"
        )
    results = {
        METRIC: sum(s["i2v_subject"] for s in scores) / len(scores),
        "samples": scores,
    }
    (output / "scores.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    score(Path("/outputs"))

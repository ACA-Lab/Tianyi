"""Score the 15 CMHT image–video pairs with VBench-I2V DINO and DreamSim."""

import json
from pathlib import Path

import torch

from evaluation.vbench_i2v._judge_assets import prepare_judges
from evaluation.vbench_i2v._score import decode_all_frames


def main(*, device="cuda", threads=8):
    output = Path("/outputs")
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    if len(requests) != 15:
        raise ValueError(f"Expected 15 CMHT requests, found {len(requests)}")
    pairs = [(row["image"], row["output"]) for row in requests]
    for _, video in pairs:
        if decode_all_frames(video) != 29:
            raise ValueError(f"Expected 29 decoded frames in {video}")

    torch.set_num_threads(threads)
    torch.manual_seed(0)
    work = output / "judges"
    with prepare_judges(work):
        from dreamsim import dreamsim
        from vbench2_beta_i2v.i2v_background import i2v_background
        from vbench2_beta_i2v.i2v_subject import i2v_subject

        dino = (
            torch.hub.load("/opt/dino", "dino_vitb16", source="local").to(device).eval()
        )
        dino.requires_grad_(False)
        subject, subject_rows = i2v_subject(dino, pairs, device)
        del dino
        if device == "cuda":
            torch.cuda.empty_cache()
        dream, _ = dreamsim(
            pretrained=True, device=device, cache_dir=str(work / "models")
        )
        background, background_rows = i2v_background(dream, pairs, device)

    per_sample = [
        {
            "seed": request["seed"],
            "video": request["output"],
            "i2v_subject": float(subject_row["video_results"]),
            "i2v_background": float(background_row["video_results"]),
        }
        for request, subject_row, background_row in zip(
            requests, subject_rows, background_rows, strict=True
        )
    ]
    metrics = {
        "vbench_i2v_subject_proxy": float(subject),
        "vbench_i2v_background_proxy": float(background),
        "per_sample": per_sample,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

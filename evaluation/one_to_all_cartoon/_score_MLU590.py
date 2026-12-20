"""Score only the prediction half of the 12 One-to-All cartoon clips."""

import json
import subprocess
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download
from vbench2_beta_i2v.i2v_subject import i2v_subject

from evaluation.vbench_i2v._judge_assets import REPO, REVISION
from evaluation.vbench_i2v._score import decode_all_frames


def score(output):
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    if len(requests) != 12:
        raise ValueError(f"Expected 12 cartoon pairs, got {len(requests)}")
    predictions = output / "predictions"
    predictions.mkdir(exist_ok=True)
    pairs = []
    for row in requests:
        composite = output / "generated" / (row["name"] + "_ref_2.0_pose_1.5.mp4")
        prediction = predictions / (row["name"] + ".mkv")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                composite,
                "-vf",
                "crop=iw/2:ih:iw/2:0",
                "-an",
                "-c:v",
                "ffv1",
                "-level",
                "3",
                "-pix_fmt",
                "yuv420p",
                prediction,
            ],
            check=True,
        )
        frames = decode_all_frames(prediction)
        if frames != 49:
            raise ValueError(f"{prediction.name} has {frames} frames, expected 49")
        # VBench dispatches by suffix. Keep the lossless FFV1 stream for Decord.
        alias = prediction.with_suffix(".mp4")
        if alias.is_symlink():
            alias.unlink()
        alias.symlink_to(prediction.name)
        pairs.append((row["reference"], str(alias)))

    torch.set_num_threads(8)
    torch.mlu.set_device(0)
    torch.backends.mlu.matmul.allow_tf32 = False
    weight = hf_hub_download(
        REPO, "dino_model/dino_vitbase16_pretrain.pth", revision=REVISION
    )
    model = torch.hub.load("/opt/dino", "dino_vitb16", source="local", pretrained=False)
    model.load_state_dict(torch.load(weight, map_location="cpu"), strict=True)
    model.to("mlu:0").eval().requires_grad_(False)
    aggregate, samples = i2v_subject(model, pairs, "mlu:0")
    result = {
        "vbench_i2v_subject_cartoon12_proxy": float(aggregate),
        "samples": samples,
    }
    (output / "scores.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    score(Path("/outputs"))

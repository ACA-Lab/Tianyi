"""Run VBench-I2V's DINO subject metric on the prepared CMHT pairs."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from vbench2_beta_i2v import i2v_subject

from evaluation.vbench_i2v._judge_assets import REPO, REVISION
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    output = Path("/outputs")
    rows = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    if len(rows) != 15:
        raise ValueError(f"Expected 15 CMHT requests, found {len(rows)}")

    torch.set_num_threads(8)
    torch.manual_seed(0)
    set_precision(convolution_tf32=False)
    checkpoint = hf_hub_download(
        REPO, "dino_model/dino_vitbase16_pretrain.pth", revision=REVISION
    )
    dino = torch.hub.load("/opt/dino", "dino_vitb16", source="local", pretrained=False)
    dino.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    dino.to("mlu:0").eval().requires_grad_(False)

    # The original VBench scorer opens each path. Only replace its decode and resize steps.
    prepared = output / "prepared"

    def image_tensor(image):
        name = Path(image.filename).parent.name
        return torch.from_numpy(np.load(prepared / f"{name}_image.npy"))

    def video_tensor(path):
        return torch.from_numpy(np.load(prepared / f"{Path(path).stem}_frames.npy"))

    i2v_subject.dino_transform_Image_internet = lambda: image_tensor
    i2v_subject.load_video = video_tensor
    i2v_subject.dino_transform_internet = torch.nn.Identity
    pairs = [(row["image"], row["output"]) for row in rows]
    score, records = i2v_subject.i2v_subject(dino, pairs, "mlu:0")
    metrics = {"vbench_i2v_subject_proxy": float(score), "per_sample": records}
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    print(f"VBench-I2V subject consistency: {score:.10f}")


if __name__ == "__main__":
    main()
